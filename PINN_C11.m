%% PINN uncertainties quantification metodo nostro

if canUseGPU

    gpu = gpuDevice();
    reset(gpu)

    gpu = gpuDevice();
    disp(gpu)
    wait(gpu)

end


clear all; clc;

%%

load input_UNC.mat


%%  Preparo le grandezze per la rete

xall = [Meas.xu Meas.xf];

d_x = dlarray(xall,'CB');
d_f = dlarray(Meas.f,'CB');
d_u = dlarray(Meas.u,'CB');
d_l = dlarray(Data.l, 'CB');

su = 1e-2;
sum = su;

d_sum = dlarray(sum, 'CB');
d_su = dlarray(su, 'CB');

figure(1)
subplot(2,2,3)
plot(d_x(1:2), d_u, '.b', "MarkerSize", 12)
grid on
axis([-0.7 0.7 -2 2])
xlabel("x")
ylabel("u_{MIS}")
subplot(2,2,4)
plot(d_x(3:end), d_f, '.b', "MarkerSize", 12)
grid on
axis([-0.7 0.7 -2 2])
xlabel("x")
ylabel("f_{MIS}")

%% Opzioni di Training

Training.IterationsPerEpoch = 100;
Training.MiniBatchSize = 1000;
Training.NumberOfPhysicsPoints = Training.IterationsPerEpoch*Training.MiniBatchSize;
Training.ExecutionEnvironment = "auto"; 
Training.LearningRate0 = 1e-4;
Training.DecayRate = 1e-4;

alpha = 1;
rapp =su./sum;

%% Trasformo in gpuArray

if (Training.ExecutionEnvironment == 'gpu') ||...
        ((Training.ExecutionEnvironment == 'auto')  && canUseGPU)

    d_x = gpuArray(d_x);
    d_f = gpuArray(d_f);
    d_u = gpuArray(d_u);
    d_l = gpuArray(d_l);

    d_sum = gpuArray(d_sum);
    d_su = gpuArray(d_su);

end

%% Preparazione della mappa

dx = abs(Data.x(2) - Data.x(1));

points = sobolset(1); 
points = points(1:Training.NumberOfPhysicsPoints,:);

x_p = points.*(abs(Data.x(end) - Data.x(1))) + Data.x(1);
f_p = interp1(Meas.xf,Meas.f,x_p);

points = arrayDatastore([x_p,f_p]); 

mbq = minibatchqueue(points, ...
    MiniBatchSize=Training.MiniBatchSize, ...
    MiniBatchFormat="BC", ...
    OutputEnvironment=Training.ExecutionEnvironment);

clear points

%% Vettori per il plot

xplot = linspace(Data.x(1),Data.x(end),200);
d_xplot = dlarray(xplot, 'CB');

fplot =interp1(Meas.xf, Meas.f, xplot);

%% Inizializzazione della rete neurale

Layer = [20 20 20 20 20 20 20 20];

X = next(mbq);
x = X(1,:);

% Initialisation
[Y,parameters] = NeuralNetwork_C11(x,0,Layer,[]);

% % Carico una rete vecchia
% load("Best_results_C11_208_noLOG.mat");

% Test
Y = NeuralNetwork_C11(x,1,Layer,parameters);

reset(mbq)
clear x y X

%% Initialisation best results

% Loss_best = 3.*alpha.*log(rapp);
Loss_best = 1;

%% Inizializzazione parametri training

iteration = 0;

averageGrad = [];
averageSqGrad = [];

accfun = dlaccelerate(@ModelGradient_C11);


figure(1)
clf
for epoch = 1 : 10000

    reset(mbq)

    for i = 1 : Training.IterationsPerEpoch

        iteration = iteration + 1;

        % Physics points
        X = next(mbq);
        xp = X(1,:);
        fp = X(2,:);

        d_ut = normrnd(d_u, d_su);
        

        % Model Gradient
        [gradients,Loss,Loss_p,Loss_b,Losses] = dlfeval(accfun,parameters,Layer,...
                                   d_x,fp,d_ut,d_l,...
                                    d_sum,...
                                    xp,...
                                    alpha);

        % Learning Rate
        LearningRate = Training.LearningRate0./(1+Training.DecayRate*iteration);

        % LearningRate = Training.LearningRate0;


        % Update the network parameters using the adamupdate function.
        [parameters,averageGrad,averageSqGrad] = adamupdate(parameters,gradients,averageGrad, ...
            averageSqGrad,iteration,LearningRate);

    end

    % Plot stato avanzamento
  
    figure(1)
   
    subplot(2,2,1)
    plot(epoch,Loss,'.b','MarkerSize',16)
    hold on
    set(gca,'YScale','log')

    subplot(2,2,2)
    plot(epoch,Loss_p,'.b','MarkerSize',16)
    hold on
    plot(epoch,Loss_b*alpha,'.r','MarkerSize',16)
    set(gca,'YScale','log')
    legend("Physics","Boundaries")

    Y = NeuralNetwork_C11(d_xplot,1,Layer,parameters);
    u = double(extractdata(gather(Y(1,:))));
    su = double(extractdata(gather(Y(2,:))));

    subplot(2,2,3)
    hold off
    errorbar(xplot,u,su,'b')
    grid on
    axis([-0.7 0.7 -2 2])
    hold on
    plot([d_x(1) d_x(end)], d_u, '.r', "MarkerSize", 15)
    grid on
    legend("u_{MIS}","u_{PINN}")

    subplot(2,2,4)
    plot(xplot,fplot,'b') 
    grid on
    axis([-0.7 0.7 -2 2])
 
    drawnow

    disp(Losses)
    disp(epoch)

    %% Salvataggio

    Loss = double(extractdata(gather(Loss)));

    if Loss < Loss_best

        Loss_best = Loss;

        save("Best_results_C11_208_noLOG_2","parameters","Layer","LearningRate","alpha",...
            "Losses","Loss","epoch")

        disp("Aggia salvato")

    end

end





