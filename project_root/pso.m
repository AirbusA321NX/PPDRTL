%% Leaf Image -> DWT+SWT -> (PSO / DPSO / FODPSO) Segmentation -> Feature Extraction -> Linear Regression
% Save as Leaf_AQI_PSO_Pipeline.m
clc; clear; close all;

%% ========== USER PARAMETERS ==========
imageFolder = 'LeafImages';      % folder of leaf images
aqiFile     = 'AQI_values.xlsx'; % Excel file with ImageName & AQI
useSwarm    = 'FODPSO';          % options: 'PSO', 'DPSO', 'FODPSO' (select segmentation method)
waveletName = 'db4';
swtLevel    = 1;                 % level for swt2
dwtLevel    = 1;                 % level for dwt2
numParticles = 30;               % swarm size
maxIter = 80;                    % swarm iterations
rng(1);                          % reproducible

%% ========== READ DATA ==========
dataAQI = readtable(aqiFile);
imgFiles = dir(fullfile(imageFolder,'*.jpg'));
if isempty(imgFiles)
    imgFiles = dir(fullfile(imageFolder,'*.png'));
end
N = numel(imgFiles);
if N==0
    error('No images found in %s', imageFolder);
end

Features = [];
Targets  = [];

%% ========== MAIN LOOP: process each image ==========
for i = 1:N
    fprintf('Processing %d/%d : %s\n', i, N, imgFiles(i).name);
    Iorig = imread(fullfile(imageFolder, imgFiles(i).name));
    if size(Iorig,3)==3
        Igray = rgb2gray(Iorig);
    else
        Igray = Iorig;
    end
    Igray = im2double(Igray);
    % Basic denoising
    Ifilt = wiener2(Igray,[5 5]);
    
    %% ---- DWT preprocessing (multi-resolution smoothing) ----
    % apply single-level DWT then reconstruct approximation to reduce noise
    [cA,cH,cV,cD] = dwt2(Ifilt, waveletName);
    recA = idwt2(cA,cH,cV,cD,waveletName); % approx reconstruction (same size)
    img_dwt = recA;
    
    %% ---- SWT preprocessing (shift-invariant denoising) ----
    % use level = swtLevel
    try
        [swa,swv,swd] = swt2(img_dwt, swtLevel, waveletName);
        % reconstruct with iswt2 if available; else use approximation directly
        img_swt = iswt2(swa, swv, swd, waveletName);
    catch
        % fallback if iswt2 not available for your MATLAB version
        img_swt = img_dwt;
    end
    
    %% ---- CHOOSE INPUT FOR SEGMENTATION ----
    segInput = img_swt;
    
    %% ---- SEGMENTATION VIA SWARM (threshold optimization) ----
    % We will optimize a single threshold T in [0,1] to maximize Otsu-like between-class variance (or similar).
    % Particle encodes threshold value in [0,1]
    switch upper(useSwarm)
        case 'PSO'
            bestT = pso_threshold(segInput, numParticles, maxIter);
        case 'DPSO'
            bestT = dpso_threshold(segInput, numParticles, maxIter);
        case 'FODPSO'
            bestT = fodpso_threshold(segInput, numParticles, maxIter);
        otherwise
            error('Unknown swarm method: %s', useSwarm);
    end
    
    BW = segInput >= bestT;    % segmented mask (leaf candidate)
    % Postprocess mask: keep largest connected component (leaf)
    BW = imfill(BW,'holes');
    BW = bwareaopen(BW, round(numel(BW)*0.001)); % remove tiny
    cc = bwconncomp(BW);
    if cc.NumObjects>1
        stats = regionprops(cc,'Area');
        [~,idx] = max([stats.Area]);
        mask = false(size(BW));
        mask(cc.PixelIdxList{idx}) = true;
        BW = mask;
    end
    
    %% ---- FEATURE EXTRACTION in segmented region ----
    % Use grayscale region
    leafPixels = segInput(BW);
    % 1) Standard deviation
    feat_std = std(leafPixels(:));
    % 2) Entropy
    feat_entropy = entropy(leafPixels);
    % 3) Contrast - using gray-level co-occurrence matrix (GLCM)
    % Prepare a small patch or quantize region
    try
        q = graycomatrix(im2uint8(segInput).*uint8(BW), 'Offset', [0 1]);
        statsGLCM = graycoprops(q,{'Contrast'});
        feat_contrast = statsGLCM.Contrast;
    catch
        % fallback contrast as local variance
        feat_contrast = var(leafPixels(:));
    end
    
    % 4) Band-value proxies: use RGB means as proxies for 400-500, 500-600, 600-700 nm
    if size(Iorig,3)==3
        R = im2double(Iorig(:,:,1));
        G = im2double(Iorig(:,:,2));
        Bc= im2double(Iorig(:,:,3));
        % compute mean intensity of each channel within mask (mapped to bands)
        band1 = mean(R(BW(:))); % proxy 400-500 nm (approx)
        band2 = mean(G(BW(:))); % proxy 500-600 nm
        band3 = mean(Bc(BW(:)));% proxy 600-700 nm
    else
        % grayscale fallback
        band1 = mean(leafPixels(:));
        band2 = band1;
        band3 = band1;
    end
    
    % Combine features
    fv = [feat_contrast, feat_entropy, feat_std, band1, band2, band3];
    Features = [Features; fv];
    
    % Target AQI mapping
    idx = find(strcmp(dataAQI.ImageName, imgFiles(i).name));
    if isempty(idx)
        warning('No AQI entry for %s — skipping', imgFiles(i).name);
        Targets = [Targets; NaN];
    else
        Targets = [Targets; dataAQI.AQI(idx)];
    end
    
    % Optionally show first images for debug
    if i==1
        figure('Name','Debug Example','Position',[50 50 900 400]);
        subplot(1,3,1); imshow(Iorig); title('Original');
        subplot(1,3,2); imshow(segInput,[]); title('Preprocessed Input');
        subplot(1,3,3); imshow(BW); title(sprintf('Segmented (T=%.3f)',bestT));
    end
end

%% Remove rows without target
validIdx = ~isnan(Targets);
Features = Features(validIdx,:);
Targets  = Targets(validIdx);

%% ========== NORMALIZE FEATURES ==========
X = normalize(Features);

%% ========== TRAIN-TEST SPLIT ==========
cv = cvpartition(size(X,1),'HoldOut',0.2);
Xtrain = X(training(cv),:); Ytrain = Targets(training(cv));
Xtest  = X(test(cv),:);    Ytest  = Targets(test(cv));

%% ========== LINEAR REGRESSION ==========
mdl = fitlm(Xtrain,Ytrain);
YPred = predict(mdl, Xtest);

%% ========== METRICS ==========
RMSE = sqrt(mean((Ytest-YPred).^2));
MAE  = mean(abs(Ytest-YPred));
R2   = 1 - sum((Ytest-YPred).^2)/sum((Ytest-mean(Ytest)).^2);

fprintf('\n--- Linear Regression Results (using %s segmentation) ---\n', useSwarm);
fprintf('R^2 = %.4f\nRMSE = %.4f\nMAE  = %.4f\n', R2, RMSE, MAE);

%% ========== PLOT ==========
figure;
scatter(Ytest, YPred, 'filled'); hold on;
plot(min(Ytest):max(Ytest), min(Ytest):max(Ytest), '--k'); hold off;            
xlabel('Actual AQI'); ylabel('Predicted AQI');
title(sprintf('AQI Prediction (Segmentation: %s)', useSwarm));
grid on;

%% ========== SAVE MODEL ==========
save(['LeafAQI_Model_' useSwarm '.mat'],'mdl','useSwarm');

%% ========== SWARM FUNCTIONS ==========
function bestT = pso_threshold(img, swarmSize, maxIter)
% Standard PSO optimizing an Otsu-like objective (between-class variance)
    imgVec = img(:);
    % objective function: maximize between class variance
    obj = @(T) -otsu_obj(imgVec, T); % minimize negative (so maximization)
    % initialize particles in [0,1]
    x = rand(swarmSize,1);
    v = zeros(swarmSize,1);
    pbest = x; pbestVal = arrayfun(obj, pbest);
    [gbestVal, gidx] = min(pbestVal); gbest = pbest(gidx);
    w = 0.9; c1 = 2; c2 = 2;
    for iter = 1:maxIter
        w = 0.9 - (0.7*(iter/maxIter)); % inertia decay
        for p = 1:swarmSize
            v(p) = w*v(p) + c1*rand*(pbest(p)-x(p)) + c2*rand*(gbest - x(p));
            x(p) = x(p) + v(p);
            x(p) = max(0,min(1,x(p)));
            val = obj(x(p));
            if val < pbestVal(p)
                pbest(p) = x(p); pbestVal(p) = val;
                if val < gbestVal
                    gbestVal = val; gbest = x(p);
                end
            end
        end
    end
    bestT = gbest;
end

function bestT = dpso_threshold(img, swarmSize, maxIter)
% Diversity-enhanced PSO (DPSO): PSO with mutation step inspired by DE to
% avoid premature convergence. Implementation: after PSO velocity update,
% apply a DE-like differential mutation occasionally.
    imgVec = img(:);
    obj = @(T) -otsu_obj(imgVec, T);
    x = rand(swarmSize,1); v = zeros(swarmSize,1);
    pbest = x; pbestVal = arrayfun(obj,pbest);
    [gbestVal, gidx] = min(pbestVal); gbest = pbest(gidx);
    w = 0.9; c1 = 1.8; c2 = 1.8; F = 0.5; CR = 0.6;
    for iter=1:maxIter
        w = 0.9 - 0.7*(iter/maxIter);
        for p=1:swarmSize
            % PSO update
            v(p) = w*v(p) + c1*rand*(pbest(p)-x(p)) + c2*rand*(gbest - x(p));
            xnew = x(p) + v(p);
            % with probability perform DE-like mutation using two random particles
            if rand < 0.25
                idxs = randperm(swarmSize,3);
                donor = x(idxs(1)) + F*(x(idxs(2)) - x(idxs(3)));
                if rand < CR
                    xnew = donor;
                end
            end
            x(p) = max(0,min(1,xnew));
            val = obj(x(p));
            if val < pbestVal(p)
                pbest(p) = x(p); pbestVal(p) = val;
                if val < gbestVal
                    gbestVal = val; gbest = x(p);
                end
            end
        end
    end
    bestT = gbest;
end

function bestT = fodpso_threshold(img, swarmSize, maxIter)
% Fractional-order DPSO (FODPSO) - uses a fractional inertia term (alpha)
% to simulate "memory" with a fractional calculus inspired decay:
% velocity accumulation includes previous fractional memory.
    imgVec = img(:);
    obj = @(T) -otsu_obj(imgVec, T);
    x = rand(swarmSize,1); v = zeros(swarmSize,1);
    pbest = x; pbestVal = arrayfun(obj,pbest);
    [gbestVal, gidx] = min(pbestVal); gbest = pbest(gidx);
    w0 = 0.9; c1 = 1.8; c2 = 1.8; alpha = 0.8; % alpha in (0,1) fractional memory
    % fractional memory term M accumulates past velocities scaled by alpha
    M = zeros(swarmSize,1);
    for iter=1:maxIter
        w = w0*(1 - (iter/maxIter)*0.8); % decreasing base inertia
        for p=1:swarmSize
            % fractional memory update
            M(p) = alpha*M(p) + v(p);
            v(p) = w*M(p) + c1*rand*(pbest(p)-x(p)) + c2*rand*(gbest - x(p));
            x(p) = x(p) + v(p);
            x(p) = max(0,min(1,x(p)));
            val = obj(x(p));
            if val < pbestVal(p)
                pbest(p) = x(p); pbestVal(p) = val;
                if val < gbestVal
                    gbestVal = val; gbest = x(p);
                end
            end
        end
    end
    bestT = gbest;
end

function score = otsu_obj(imgVec, T)
% Otsu-like objective (we will compute between-class variance). We want
% to maximize between-class variance -> in minimizer form return negative.
    % Ensure T in [0,1]
    T = max(0,min(1,T));
    class1 = imgVec(imgVec <= T);
    class2 = imgVec(imgVec > T);
    if isempty(class1) || isempty(class2)
        score = inf; return;
    end
    w1 = numel(class1)/numel(imgVec);
    w2 = numel(class2)/numel(imgVec);
    mu1 = mean(class1); mu2 = mean(class2);
    % between-class variance
    sigma_b2 = w1*w2*(mu1 - mu2)^2;
    score = -sigma_b2; % negative because optimization routine minimizes
end
