%% Fusion of ViT image features + FTIR spectra for AQI prediction
clc; clear; close all;

% Get current script folder automatically
scriptDir = fileparts(mfilename('fullpath'));

% Build paths relative to script
dataDir    = fullfile(scriptDir, '..', 'data');
resultsDir = fullfile(scriptDir, '..', 'results');

labelFile  = fullfile(dataDir, 'labels.csv');   % AQI labels
ftirFile   = fullfile(dataDir, 'ftir.csv');     % FTIR features
outFile    = fullfile(resultsDir, 'fusion_metrics.csv');

if ~exist(resultsDir,'dir')
    [success,msg] = mkdir(resultsDir);
    if ~success
        error("Could not create results folder: %s",msg);
    end
end


%% Load labels
if exist(labelFile,'file')~=2
    error("File not found: %s",labelFile);
end
labelsTbl = readtable(labelFile);
y = labelsTbl.AQI;   % assumes column "AQI"

%% Load FTIR data
if exist(ftirFile,'file')~=2
    error("File not found: %s",ftirFile);
end
ftirTbl = readtable(ftirFile);
ftirFeatures = table2array(ftirTbl);

%% Dummy ViT features (replace with real ViT later)
rng(1);
imgFeatures = rand(size(ftirFeatures,1), 16); % 16-dim dummy ViT vector

%% Align dataset
N = min([size(imgFeatures,1), size(ftirFeatures,1), size(y,1)]);
X = [imgFeatures(1:N,:) , ftirFeatures(1:N,:)]; % fusion features
Y = y(1:N);

%% Train/test split
cv = cvpartition(N,'HoldOut',0.2);
idxTrain = training(cv); idxTest = test(cv);

Xtrain = X(idxTrain,:); Ytrain = Y(idxTrain);
Xtest  = X(idxTest,:);  Ytest  = Y(idxTest);

%% Train regression model
disp('Training fusion regression model...');
fusionMdl = fitrnet(Xtrain,Ytrain, ...
    'Standardize',true, ...
    'LayerSizes',[32 16]);

%% Predict
Ypred = predict(fusionMdl,Xtest);

%% Metrics
R2   = 1 - sum((Ytest-Ypred).^2)/sum((Ytest-mean(Ytest)).^2);
RMSE = sqrt(mean((Ytest-Ypred).^2));
MAE  = mean(abs(Ytest-Ypred));
accuracy = corr(round(Ytest),round(Ypred))^2;

% F1 proxy (binary AQI > 100)
thresh = 100;
trueCats = categorical(Ytest>thresh);
predCats = categorical(Ypred>thresh);
confMat = confusionmat(trueCats,predCats);
F1 = 2*diag(confMat)./(sum(confMat,2)+sum(confMat,1)');
F1 = mean(F1(~isnan(F1)));

%% Save results
results = table("PhylloML-ViT+FTIR", R2, RMSE, MAE, accuracy, F1);
writetable(results, outFile);

disp('Fusion model done. Results saved.');

%% 📊 Plot scatter
figure;
scatter(Ytest,Ypred,80,'filled'); grid on;
xlabel('Actual AQI'); ylabel('Predicted AQI');
title(sprintf('Fusion Model (R^2=%.2f, RMSE=%.2f)',R2,RMSE));
refline(1,0);
saveas(gcf, fullfile(resultsDir,'fusion_scatter.png'));
