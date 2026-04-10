
clc;
clear;
close all;

%% Step 1: Load Data
data = readtable('/MATLAB Drive/LTdata.xlsx');
disp("Table Variable Names:");
disp(data.Properties.VariableNames);

% Input features
X = [data.Contrast, data.Entropy, data.StandardDeviation, data.Absorbance];

% Target variable (e.g., PM2.5)
Y = data.O3;

%% Step 2: Split Data into Training and Testing Sets
cv = cvpartition(size(X,1), 'HoldOut', 0.3);
XTrain = X(training(cv), :);
YTrain = Y(training(cv));
XTest  = X(test(cv), :);
YTest  = Y(test(cv));

%% Step 3: Define ViT-Inspired Regression Network (No transformer layer)
inputSize = size(X,2);  % 4 features

layers = [
    featureInputLayer(inputSize, "Name", "input")

    fullyConnectedLayer(128, "Name", "fc1")
    reluLayer("Name", "relu1")

    fullyConnectedLayer(64, "Name", "fc2")
    reluLayer("Name", "relu2")

    fullyConnectedLayer(32, "Name", "fc3")
    reluLayer("Name", "relu3")

    fullyConnectedLayer(1, "Name", "regressor")
    regressionLayer("Name", "output")
];

%% Step 4: Training Options
options = trainingOptions("adam", ...
    'MaxEpochs', 50, ...
    'MiniBatchSize', 4, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

%% Step 5: Train the Network Using Table Input
trainTable = array2table(XTrain);
trainTable.Y = YTrain;  % Append output column

inputNames = ["Contrast", "Entropy", "StdDev", "Absorbance"];
trainTable.Properties.VariableNames(1:4) = inputNames;

layers(1) = featureInputLayer(4, 'Name', 'input');

net = trainNetwork(trainTable, layers, options);

%% Step 6: Predict and Evaluate
testTable = array2table(XTest);
testTable.Properties.VariableNames(1:4) = inputNames;

YPred = predict(net, testTable);

disp("Predicted O3 values:");
disp(YPred);

disp("Actual O3 values:");
disp(YTest);

rmse = sqrt(mean((YTest - YPred).^2));
r2 = corr(YTest, YPred)^2;

fprintf('RMSE: %.2f\n', rmse);
fprintf('R² Score: %.2f\n', r2);

figure;
plot(YTest, 'b-o'); hold on;
plot(YPred, 'r-*');
legend('Actual', 'Predicted');
xlabel('Sample Index'); ylabel('O3 Value');
title('Predicted vs Actual O3');
grid on;

%% Step 7: Predict on a New Sample (optional)
newLeaf = [170, 180, 175, 0.29];
predictedO3 = predict(net, newLeaf);
fprintf('Predicted O3 (New Leaf): %.2f\n', predictedO3);
