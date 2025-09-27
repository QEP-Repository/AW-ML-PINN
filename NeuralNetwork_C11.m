
function [X,parameters] = NeuralNetwork_C11(X,predict,Layer,parameters)


if predict == 0

    % Initialisation

    % Hidden Layers
    for i = 1 : length(Layer)

        parameters.("p"+i).weights = dlarray(randn(Layer(i),size(X,1)))/length(Layer).^0.5;
        parameters.("p"+i).bias = dlarray(zeros(Layer(i),1));

        X = fullyconnect(X,parameters.("p"+i).weights,parameters.("p"+i).bias);
        X = tanh(X);

    end

    % Output Layer
    parameters.("output").weights = dlarray(randn(2,size(X,1)));
    parameters.("output").bias = dlarray(zeros(2,1));

    X = fullyconnect(X,parameters.("output").weights,parameters.("output").bias);

else

    % Prediction

    % Hidden Layers
    for i = 1 : length(Layer)

        X = fullyconnect(X,parameters.("p"+i).weights,parameters.("p"+i).bias);
        X = tanh(X);

    end

    % Output Layer
    X = fullyconnect(X,parameters.("output").weights,parameters.("output").bias);

    X(2,:) = exp(X(2,:))./(1+exp(0.9*X(2,:)))+1e-4;  


end

end
