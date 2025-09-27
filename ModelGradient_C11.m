%% Model Gradient Function

function [gradients,Loss,Loss_p,Loss_b,Losses] = ModelGradient_C11(parameters,Layer,...
                                    d_x,d_f,d_u,lambda,...
                                    smu,...
                                    xp,...
                                    alpha)
% %% scala
% 
% y_scale = 10;
% k_scale = 100;
x_scale = 0.1;

%% Strutturo le Loss

% Loss Misure f

Y = NeuralNetwork_C11(d_x,1,Layer,parameters);

u = Y(1,1:2);
su = Y(2,1:2);

Loss_b = mean(log((su./smu)+0.5.*(u-d_u).^2./(su).^2)); % NLL per u


%Loss Physics

Y = NeuralNetwork_C11(xp,1,Layer,parameters);

u = Y(1,:);
su = Y(2,:);

sg = lambda.*(su)./(x_scale.^2);
smg = lambda.*(smu)./(x_scale.^2);
% sg1 = sg + smg;

% caso A : aggiungo la normalizzazione di sg

dudx = dlgradient(sum(u,'all'),xp, "EnableHigherDerivatives", true);
d2udx2 = dlgradient(sum(dudx,'all'), xp);

dsgdx = dlgradient(sum(sg,'all'),xp, "EnableHigherDerivatives", true);
d2sgdx2 = dlgradient(sum(dsgdx,'all'), xp);

g = lambda.*d2udx2-d_f; 

% Loss_p= mean(log(sg1./smg) + (g.^2+lambda.*d2sgdx2.^2)./(2.*sg1.^2));
Loss_p= mean((g.^2+lambda.*d2sgdx2.^2)./(2.*smg.^2));


%% Losses

Loss = Loss_b + alpha*Loss_p;

gradients = dlgradient(Loss, parameters);

%%

Losses = [Loss_b Loss_p];

end
