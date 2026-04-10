function compare_pollutant_models_5fold()
clc; clear; close all;

%% Step 1: Load Data
data = readtable('/MATLAB Drive/leaf  and ftir and cpcb value.xlsx');

disp("Column Names in Excel:");
disp(data.Properties.VariableNames);

% Input features (check names in your Excel!)
X = [data.Contrast, data.Entropy, data.StandardDeviation, data.Absorbance];
Y = data.PM2_5;   % Target pollutant (change if using PM10, NO2, etc.)

%% Step 2: 5-Fold Cross Validation Setup
cv = cvpartition(size(X,1),'KFold',5);

% Store results
rmseTree = zeros(cv.NumTestSets,1);  r2Tree = zeros(cv.NumTestSets,1);
rmseRF   = zeros(cv.NumTestSets,1);  r2RF   = zeros(cv.NumTestSets,1);
rmseSVM  = zeros(cv.NumTestSets,1);  r2SVM  = zeros(cv.NumTestSets,1);
rmseNN   = zeros(cv.NumTestSets,1);  r2NN   = zeros(cv.NumTestSets,1);

%% Step 3: Cross-validation loop
for i = 1:cv.NumTestSets
    fprintf("Running Fold %d/%d...\n",i,cv.NumTestSets);

    % Split Train/Test for this fold
    XTrain = X(training(cv,i),:);
    YTrain = Y(training(cv,i));
    XTest  = X(test(cv,i),:);
    YTest  = Y(test(cv,i));

    %% (a) Decision Tree
    treeModel = fitrtree(XTrain,YTrain);
    YPred = predict(treeModel,XTest);
    rmseTree(i) = sqrt(mean((YTest - YPred).^2));
    r2Tree(i)   = corr(YTest,YPred)^2;

    %% (b) Random Forest (Bagging Ensemble)
    rfModel = fitrensemble(XTrain,YTrain,'Method','Bag');
    YPred = predict(rfModel,XTest);
    rmseRF(i) = sqrt(mean((YTest - YPred).^2));
    r2RF(i)   = corr(YTest,YPred)^2;

    %% (c) Support Vector Machine (SVM Regression)
    svmModel = fitrsvm(XTrain,YTrain,'KernelFunction','rbf');
    YPred = predict(svmModel,XTest);
    rmseSVM(i) = sqrt(mean((YTest - YPred).^2));
    r2SVM(i)   = corr(YTest,YPred)^2;

    %% (d) Neural Network (ViT-MLP style)
    inputSize = size(X,2);
    layers = [
        featureInputLayer(inputSize,"Name","input")
        fullyConnectedLayer(128,"Name","fc1")
        reluLayer("Name","relu1")
        fullyConnectedLayer(64,"Name","fc2")
        reluLayer("Name","relu2")
        fullyConnectedLayer(32,"Name","fc3")
        reluLayer("Name","relu3")
        fullyConnectedLayer(1,"Name","regressor")
        regressionLayer("Name","output")
    ];

    options = trainingOptions("adam", ...
        'MaxEpochs', 100, ...
        'MiniBatchSize', 8, ...
        'Verbose', false, ...
        'Plots','none');

    % Train/test tables for Neural Net
    trainTable = array2table(XTrain);
    trainTable.Y = YTrain;
    trainTable.Properties.VariableNames(1:4) = ["Contrast","Entropy","StandardDeviation","Absobance"];

    testTable = array2table(XTest);
    testTable.Properties.VariableNames(1:4) = ["Contrast","Entropy","StandardDeviation","Absobance"];

    net = trainNetwork(trainTable,layers,options);
    YPred = predict(net,testTable);

    rmseNN(i) = sqrt(mean((YTest - YPred).^2));
    r2NN(i)   = corr(YTest,YPred)^2;
end

%% Step 4: Average Results Across Folds
results = table( ...
    ["Decision Tree"; "Random Forest"; "SVM"; "Neural Net (ViT-MLP)"], ...
    [mean(rmseTree); mean(rmseRF); mean(rmseSVM); mean(rmseNN)], ...
    [mean(r2Tree); mean(r2RF); mean(r2SVM); mean(r2NN)], ...
    'VariableNames', {'Model','Avg_RMSE','Avg_R2'});

disp("=== Comparative Model Performance (5-Fold CV) ===");
disp(results);

%% Step 5: Visualization
figure;
bar(categorical(results.Model), results.Avg_R2);
ylabel('Average R^2 Score');
title('Model Comparison - 5 Fold Cross Validation (R^2)');

figure;
bar(categorical(results.Model), results.Avg_RMSE);
ylabel('Average RMSE');
title('Model Comparison - 5 Fold Cross Validation (RMSE)');

end
