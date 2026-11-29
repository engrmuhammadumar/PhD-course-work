%% ========================================================================
%  IT / AI-Based Fault Diagnosis  -  Term Project, Assignment-2
%  Milling Machine Health Diagnosis using Acoustic Emission (AE) signals
%  ------------------------------------------------------------------------
%  Student : Muhammad Umar            Student ID : 20245364
%  Course  : IT/AI-Based Fault Diagnosis, University of Ulsan (UIAI Lab)
%  ------------------------------------------------------------------------
%  Task-1 : Classify the working condition of the milling machine
%           (Normal / Tool fault / Bearing fault / Gear fault)  -> 4 classes
%  Task-2 : Classify the working condition AND the state of operation
%           (with work piece vs. without work piece = IDLE)     -> 7 classes
%
%  Model: 1D CNN trained on fixed-length raw AE waveform windows.
%  The 36 handcrafted features and their plots are retained for exploration.
%  Cross-validation holds out whole recordings. Every outer training split
%  has its own recording-level validation subset for the learning curves.
%  Outputs (300-dpi PNGs, CSVs, MAT file, JSON and log) go to the project folder's results subfolder.
%
%  Requirements: MATLAB R2024a or newer, Deep Learning Toolbox,
%  Signal Processing Toolbox, Statistics and Machine Learning Toolbox.
%  All functions are local. Keep milling_data.mat in cfg.projectDir and
%  run this script from MATLAB.
%  ========================================================================

clear; clc; close all;
tStart = tic;

%% ------------------------------------------------------------------------
%  0. USER CONFIGURATION  (edit the data path if needed)
%  ------------------------------------------------------------------------
cfg.projectDir = 'E:\Collaboration Work\With Faisal\Faisal AI based Fault Diagnosis Project';
cfg.dataFile   = fullfile(cfg.projectDir, 'milling_data.mat');
if ~isfile(cfg.dataFile)
    error('Dataset not found: %s', cfg.dataFile);
end
cfg.fs         = 1e6;          % sampling frequency [Hz] (1 MHz)
cfg.K          = 5;            % number of folds for K-fold cross-validation
cfg.seed       = 42;           % random seed for splits and model initialization
cfg.outDir     = fullfile(cfg.projectDir, 'results');

% Waveform preprocessing
cfg.windowPts    = 32768;  % 32.768 ms at 1 MHz, shortened for shorter recordings
cfg.maxWindows   = 16;     % maximum non-overlapping windows per recording
cfg.maxSec       = inf;    % limit the portion of each recording analyzed

% Feature extraction
cfg.nfft          = 4096;                   % Welch FFT length (244 Hz bins)
cfg.bandEdges     = [0 25 50 100 150 200 300 500]*1e3;   % PSD bands [Hz]
cfg.hitThrFactor  = 3;         % AE hit threshold = factor x median(envelope)
cfg.hdtSec        = 200e-6;    % AE hit definition time (200 us)
cfg.envFs         = 10e3;      % envelope resampled to 10 kHz
cfg.envBandEdges  = [5 50 200 1000 5000];   % envelope-spectrum bands [Hz]

% 1D CNN
cfg.maxEpochs    = 30;
cfg.miniBatch    = 32;
cfg.learnRate    = 1e-3;
cfg.valFraction  = 0.20;   % fraction of outer training recordings per class
cfg.execution    = 'auto'; % 'cpu', 'gpu', or 'auto'

% Optional manual class mapping: {'variableOrFieldName','ClassName'; ...}
% Class names: Normal, Normal_Idle, Tool_Fault, Bearing_Fault,
%              Bearing_Fault_Idle, Gear_Fault, Gear_Fault_Idle
cfg.manualMap = {};

validateattributes(cfg.K, {'numeric'}, {'scalar', 'integer', '>=', 3});
validateattributes(cfg.windowPts, {'numeric'}, {'scalar', 'integer', '>=', 32});
validateattributes(cfg.maxWindows, {'numeric'}, {'scalar', 'integer', 'positive'});
validateattributes(cfg.valFraction, {'numeric'}, {'scalar', '>', 0, '<', 1});
validateattributes(cfg.miniBatch, {'numeric'}, {'scalar', 'integer', 'positive'});
validateattributes(cfg.maxEpochs, {'numeric'}, {'scalar', 'integer', 'positive'});

rng(cfg.seed, 'twister');
if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
logFile = fullfile(cfg.outDir, 'console_log.txt');
if isfile(logFile), delete(logFile); end
diary(logFile); diary on;

fprintf('=====================================================\n');
fprintf(' Milling Machine Health Diagnosis (Assignment-2)\n');
fprintf(' MATLAB %s   |   %s\n', version, datestr(now));
fprintf('=====================================================\n\n');

%% ------------------------------------------------------------------------
%  1. LOAD DATA AND IDENTIFY RECORDINGS / CLASSES
%  ------------------------------------------------------------------------
fprintf('[1] Loading %s ...\n', cfg.dataFile);
S = load(cfg.dataFile);
fprintf('    Structure of the .mat file:\n');
topNames = fieldnames(S);
for i = 1:numel(topNames)
    printTree(S.(topNames{i}), topNames{i}, 2, 5);
end

% collect every long numeric vector (= one AE recording) and its source name
[recSig, recSrc] = collectSignals(S, '', 1000);
recLab = cell(numel(recSig), 1);
for i = 1:numel(recSig)
    recLab{i} = mapName(recSrc{i}, cfg.manualMap);
end
mapped = ~cellfun(@isempty, recLab);

if ~any(mapped)                              % names did not help -> labels
    lab = findLabels(S, numel(recSig));
    if isempty(lab)
        diary off;
        error(['Could not identify the classes automatically. Please send ' ...
               'the "Structure of the .mat file" printout above, or fill ' ...
               'cfg.manualMap in Section 0.']);
    end
    recLab = lab; mapped = true(numel(recSig), 1);
elseif ~all(mapped)
    fprintf('    Ignoring %d non-signal arrays: %s\n', sum(~mapped), ...
            strjoin(unique(recSrc(~mapped))', ', '));
end
recSig = recSig(mapped); recSrc = recSrc(mapped); recLab = recLab(mapped);
clear S;                                      % free memory

if isempty(recSig)
    error('No AE recordings were found in %s.', cfg.dataFile);
end
for r = 1:numel(recSig)
    if any(~isfinite(recSig{r}))
        error('Recording %d (%s) contains non-finite samples.', r, recSrc{r});
    end
end

% canonical class order (as listed on the assignment slide)
canon7 = {'Normal','Normal_Idle','Tool_Fault','Tool_Fault_Idle', ...
          'Bearing_Fault','Bearing_Fault_Idle','Gear_Fault','Gear_Fault_Idle'};
cls7   = canon7(ismember(canon7, recLab));
nRec   = numel(recSig);
recLen = cellfun(@numel, recSig);
fs     = cfg.fs;

if any(~ismember(recLab, canon7)) || numel(cls7) < 2
    error('Check the class labels in cfg.manualMap and the input data.');
end
recCounts = cellfun(@(c) nnz(strcmp(recLab, c)), cls7);
if min(recCounts) < 3
    error(['Each detected condition/state class needs at least three recordings ' ...
           'for separate training, validation and test splits. Counts: %s'], ...
          strjoin(compose('%s=%d', cls7, recCounts), ', '));
end
K = min(cfg.K, min(recCounts));
if K < 3
    error('Set cfg.K to at least 3 for recording-level cross-validation.');
end
fprintf('    Using %d outer folds (requested %d).\n', K, cfg.K);

fprintf('\n    Detected %d recordings in %d classes  (fs = %.0f kHz)\n', ...
        nRec, numel(cls7), fs/1e3);
fprintf('    %-20s %6s %14s %12s\n', 'Class', 'N', 'Length [pts]', 'Duration');
dsSummary = struct('class', {}, 'nRecordings', {}, 'lengthPts', {}, 'durationSec', {});
for c = 1:numel(cls7)
    m = strcmp(recLab, cls7{c});
    L = recLen(m);
    fprintf('    %-20s %6d %14d %10.4f s\n', cls7{c}, sum(m), median(L), median(L)/fs);
    dsSummary(c).class = cls7{c};  dsSummary(c).nRecordings = sum(m);
    dsSummary(c).lengthPts = median(L); dsSummary(c).durationSec = median(L)/fs;
end

%% ------------------------------------------------------------------------
%  2-3. WAVEFORM WINDOWS AND DESCRIPTIVE FEATURES
%  ------------------------------------------------------------------------
maxPts = min(recLen, round(cfg.maxSec*fs));
segPts = min(cfg.windowPts, min(maxPts));
if segPts < 32
    error('CNN windows must contain at least 32 samples. Check cfg.maxSec and cfg.windowPts.');
end
available = floor(maxPts/segPts);
perRec = min(available, cfg.maxWindows);
nWindows = sum(perRec);
wave = cell(nWindows, 1);
X = zeros(nWindows, 36);
y7 = cell(nWindows, 1);
recOf = zeros(nWindows, 1);
segOf = zeros(nWindows, 1);

fprintf('\n[2-3] Preparing %d waveform windows (%d points each) ...\n', nWindows, segPts);
row = 0;
for r = 1:nRec
    % Sample windows across the available recording when applying the cap.
    if perRec(r) == 1
        selected = ceil(available(r)/2);
    else
        selected = round(linspace(1, available(r), perRec(r)));
    end
    for segment = selected
        row = row + 1;
        idx = (segment-1)*segPts + (1:segPts);
        xs = double(recSig{r}(idx));
        xs = xs(:) - mean(xs);
        wave{row} = single(xs.');
        [f, featNames, P, fP] = extractFeatures(xs, fs, cfg);
        if row == 1
            Pall = zeros(nWindows, numel(P));
        end
        X(row, :) = f;
        Pall(row, :) = P.';
        y7{row} = recLab{r};
        recOf(row) = r;
        segOf(row) = segment;
    end
    if mod(r,20) == 0 || r == nRec
        fprintf('    %d / %d recordings processed\n', r, nRec);
    end
end
bad = ~isfinite(X);
if any(bad(:))
    fprintf('    Warning: %d non-finite feature values set to 0\n', sum(bad(:)));
    X(bad) = 0;
end
nSmp = size(X, 1);  nFeat = size(X, 2);
fprintf('    Feature matrix: %d samples x %d features\n', nSmp, nFeat);

% Labels for the two tasks
Y7 = categorical(y7, cls7);                              % Task-2 (7 classes)
cond = regexprep(y7, '_Idle$', '');
cls4 = unique(regexprep(cls7, '_Idle$', ''), 'stable');
Y4 = categorical(cond, cls4);                            % Task-1 (4 classes)

tasks(1).name  = 'Task-1: Working condition';
tasks(1).short = 'Task1';
tasks(1).y     = Y4;
tasks(2).name  = 'Task-2: Condition + operating state';
tasks(2).short = 'Task2';
tasks(2).y     = Y7;

writetable(array2table(X, 'VariableNames', matlab.lang.makeValidName(featNames)), ...
           fullfile(cfg.outDir, 'features.csv'));

%% ------------------------------------------------------------------------
%  4. FEATURE VISUALISATION AND ANALYSIS
%  ------------------------------------------------------------------------
fprintf('\n[4] Feature visualisation ...\n');
setPlotStyle(true);                       % large, bold, consistent fonts
pal7 = classColors(cls7);   lab7 = prettyClass(cls7);

% 4a. Raw AE waveforms: working state (left) vs idle state (right), 20 ms
fig = newFig(1500, 900);
tl  = tiledlayout(fig, 4, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
slots = {'Normal', 'Normal_Idle'; 'Tool_Fault', 'Tool_Fault_Idle'; ...
         'Bearing_Fault', 'Bearing_Fault_Idle'; 'Gear_Fault', 'Gear_Fault_Idle'};
nShow = min(min(recLen), round(0.02*fs));
tms   = (0:nShow-1)/fs*1e3;
yl = 0;
for c = 1:numel(cls7)
    r = find(strcmp(recLab, cls7{c}), 1);
    xx = double(recSig{r}(1:nShow));  yl = max(yl, max(abs(xx - mean(xx))));
end
for i = 1:4
    for j = 1:2
        ax = nexttile(tl);
        c  = find(strcmp(cls7, slots{i, j}));
        if isempty(c)
            axis(ax, 'off');                 % empty slot (no idle tool-fault data)
            continue;
        end
        r  = find(strcmp(recLab, cls7{c}), 1);
        xx = double(recSig{r}(1:nShow));  xx = xx - mean(xx);
        plot(ax, tms, xx, 'Color', pal7(c, :), 'LineWidth', 1.4);
        ylim(ax, 1.08*[-max(yl,eps) max(yl,eps)]);  xlim(ax, [0 tms(end)]);  grid(ax, 'on');
        title(ax, lab7{c});
        if i < 4, ax.XTickLabel = []; end
    end
end
title(tl, 'Raw AE signals - working state (left) vs. idle state (right), first 20 ms', ...
      'FontSize', 18, 'FontWeight', 'bold');
xlabel(tl, 'Time (ms)', 'FontSize', 15, 'FontWeight', 'bold');
ylabel(tl, 'Amplitude', 'FontSize', 15, 'FontWeight', 'bold');
saveFig(fig, cfg.outDir, 'fig01_raw_waveforms');

% 4b. Signal-processing example (raw / envelope + threshold / PSD / env. spectrum)
r = find(strcmp(recLab, 'Bearing_Fault'), 1);
if isempty(r), r = 1; end
xe  = double(recSig{r}(1:min(maxPts(r), max(segPts, round(0.1*fs)))));
xe  = xe - mean(xe);
env = abs(hilbert(xe));
thr = cfg.hitThrFactor*median(env);
nfx = min(cfg.nfft, 2^floor(log2(numel(xe))));
[Pe, fe] = pwelch(xe, hann(nfx), [], nfx, fs);
D   = max(1, round(fs/cfg.envFs));
eD  = resample(env - mean(env), 1, D);
if numel(eD) < 2, eD(2) = 0; end
nfe = min(2048, 2^floor(log2(numel(eD))));
[PE, fE] = pwelch(eD, hann(nfe), [], nfe, fs/D);
nZ  = min(numel(xe), round(0.01*fs));
tt  = (0:nZ-1)/fs*1e3;
fig = newFig(1500, 850);
tl  = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);
plot(ax, tt, xe(1:nZ), 'Color', [0.10 0.10 0.10], 'LineWidth', 1.4); grid(ax, 'on');
xlabel(ax, 'Time (ms)'); ylabel(ax, 'Amplitude'); title(ax, '(a) Raw AE signal (DC removed)');
ax = nexttile(tl); hold(ax, 'on');
plot(ax, tt, env(1:nZ), 'Color', [0.85 0.33 0.10], 'LineWidth', 1.5);
yline(ax, thr, '--k', 'LineWidth', 2.2);
ylim(ax, [0 1.35*max(max(env(1:nZ)), eps)]); grid(ax, 'on');
legend(ax, {'Hilbert envelope', sprintf('Hit threshold (%g x median)', cfg.hitThrFactor)}, ...
       'Location', 'north', 'Orientation', 'horizontal');
xlabel(ax, 'Time (ms)'); ylabel(ax, 'Envelope'); title(ax, '(b) Envelope and AE hit threshold');
ax = nexttile(tl); hold(ax, 'on');
plot(ax, fe/1e3, 10*log10(Pe + eps), 'Color', [0.00 0.35 0.70], 'LineWidth', 1.6);
for b = 2:numel(cfg.bandEdges)-1
    xline(ax, cfg.bandEdges(b)/1e3, ':', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.4);
end
xlim(ax, [0 fs/2/1e3]); grid(ax, 'on');
xlabel(ax, 'Frequency (kHz)'); ylabel(ax, 'PSD (dB/Hz)');
title(ax, '(c) Welch PSD (dotted lines = energy-band limits)');
ax = nexttile(tl);
plot(ax, fE, 10*log10(PE + eps), 'Color', [0.08 0.52 0.22], 'LineWidth', 1.6); grid(ax, 'on');
xlim(ax, [0 cfg.envBandEdges(end)]);
xlabel(ax, 'Frequency (Hz)'); ylabel(ax, 'PSD (dB/Hz)');
title(ax, '(d) Envelope spectrum (modulation content)');
exName = prettyClass(recLab(r));
title(tl, sprintf('Signal processing steps - example %s recording', lower(exName{1})), ...
      'FontSize', 18, 'FontWeight', 'bold');
saveFig(fig, cfg.outDir, 'fig02_signal_processing_example');

% 4c. Class-average power spectra (solid = working, dashed = idle)
fig = newFig(1500, 720);
ax  = axes(fig); hold(ax, 'on');
for c = 1:numel(cls7)
    m  = Y7 == cls7{c};
    ls = '-';  if endsWith(cls7{c}, '_Idle'), ls = '--'; end
    plot(ax, fP/1e3, 10*log10(mean(Pall(m, :), 1) + eps), 'Color', pal7(c, :), ...
         'LineStyle', ls, 'LineWidth', 2.2, 'DisplayName', lab7{c});
end
xlim(ax, [0 fs/2/1e3]); grid(ax, 'on');
xlabel(ax, 'Frequency (kHz)'); ylabel(ax, 'Mean PSD (dB/Hz)');
title(ax, 'Class-average Welch PSD (solid = working, dashed = idle)');
legend(ax, 'Location', 'eastoutside');
saveFig(fig, cfg.outDir, 'fig03_class_mean_psd');

% 4d. Feature discriminability : Fisher score (log scale, coloured by group)
Xz = zscore(X);
Xz(~isfinite(Xz)) = 0;
fisher7 = fisherScore(Xz, Y7);
fisher4 = fisherScore(Xz, Y4);
[~, ord7] = sort(fisher7, 'descend');
nTop = min(15, nFeat);
grpName = {'Time domain', 'AE parameters', 'Envelope', 'Spectral shape', ...
           'Band energy', 'Envelope spectrum'};
grpIdx  = [ones(1,9), 2*ones(1,7), 3*ones(1,2), 4*ones(1,6), ...
           5*ones(1,numel(cfg.bandEdges)-1), 6*ones(1,numel(cfg.envBandEdges))];
grpCol  = [0.30 0.30 0.30; 0.82 0.10 0.15; 0.55 0.30 0.75; ...
           0.00 0.40 0.75; 0.90 0.45 0.00; 0.08 0.52 0.22];
idx = ord7(nTop:-1:1);  v = max(fisher7(idx), eps);
xl  = [10^floor(log10(min(v))), 10^(ceil(log10(max(v))) + 0.6)];
fig = newFig(1400, 820);
ax  = axes(fig); hold(ax, 'on');
bh  = barh(ax, 1:nTop, v, 0.72, 'FaceColor', 'flat', 'EdgeColor', 'none', 'BaseValue', xl(1));
bh.CData = grpCol(grpIdx(idx), :);
for i = 1:nTop
    text(ax, v(i)*1.15, i, sprintf('%.1f', v(i)), 'VerticalAlignment', 'middle', 'FontSize', 12);
end
set(ax, 'XScale', 'log', 'YTick', 1:nTop, 'YTickLabel', prettyFeat(featNames(idx)), ...
        'TickLabelInterpreter', 'none');
xlim(ax, xl); ylim(ax, [0.3 nTop + 0.7]); grid(ax, 'on');
hp = gobjects(numel(grpName), 1);
for g = 1:numel(grpName)
    hp(g) = patch(ax, NaN, NaN, grpCol(g, :), 'EdgeColor', 'none');
end
used = unique(grpIdx(idx));
legend(ax, hp(used), grpName(used), 'Location', 'southeast');
xlabel(ax, 'Fisher score  (between-class / within-class variance, log scale)');
title(ax, sprintf('Top-%d most discriminative features (Task-2, 7 classes)', nTop));
saveFig(fig, cfg.outDir, 'fig04_fisher_score');

% 4e. Box plots of the six most discriminative features
fig = newFig(1600, 900);
tl  = tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
for j = 1:min(6, nFeat)
    ax = nexttile(tl); hold(ax, 'on');
    for c = 1:numel(cls7)
        m = Y7 == cls7{c};
        boxchart(ax, c*ones(sum(m), 1), X(m, ord7(j)), 'BoxFaceColor', pal7(c, :), ...
            'BoxFaceAlpha', 0.6, 'MarkerColor', 0.7*pal7(c, :), ...
            'LineWidth', 1.5, 'BoxWidth', 0.65);
    end
    set(ax, 'XTick', 1:numel(cls7), 'XTickLabel', shortClass(cls7), ...
            'XTickLabelRotation', 45, 'TickLabelInterpreter', 'none');
    xlim(ax, [0.4 numel(cls7) + 0.6]); grid(ax, 'on');
    ttl = prettyFeat(featNames(ord7(j)));
    title(ax, ttl{1}, 'Interpreter', 'none');
end
title(tl, 'Distribution of the six most discriminative features', 'FontSize', 18, 'FontWeight', 'bold');
xlabel(tl, '"-I" = idle state (machine running without work piece)', 'FontSize', 13, 'FontWeight', 'bold');
saveFig(fig, cfg.outDir, 'fig05_feature_boxplots');

% 4f. PCA projection
wPca = warning('off', 'all');            % rank-deficiency note is harmless
[~, score, ~, ~, expl] = pca(Xz);
warning(wPca);
noMis = false(nSmp, 1);
fig = newFig(1600, 720);
tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);
scatterClasses(ax, score(:, 1:2), Y4, cls4, noMis, {});
xlabel(ax, sprintf('PC1 (%.1f%% variance)', expl(1))); ylabel(ax, sprintf('PC2 (%.1f%% variance)', expl(2)));
title(ax, '(a) Task-1: 4 working conditions');
ax = nexttile(tl);
scatterClasses(ax, score(:, 1:2), Y7, cls7, noMis, {});
xlabel(ax, sprintf('PC1 (%.1f%% variance)', expl(1))); ylabel(ax, sprintf('PC2 (%.1f%% variance)', expl(2)));
title(ax, '(b) Task-2: condition + operating state');
title(tl, 'PCA projection of the 36-dimensional feature space', 'FontSize', 18, 'FontWeight', 'bold');
saveFig(fig, cfg.outDir, 'fig06_pca');

%% ------------------------------------------------------------------------
%  5-6. 1D CNN WITH RECORDING-LEVEL CROSS-VALIDATION
%  ------------------------------------------------------------------------
fprintf('\n[5-6] Training 1D CNNs with %d outer folds ...\n', K);
rng(cfg.seed, 'twister');
[recFold, validationRec] = recordingSplits(recLab, cls7, K, cfg.valFraction);
foldId = recFold(recOf);
splits = table((1:nRec)', recSrc, recLab, recFold, 'VariableNames', ...
    {'Recording', 'Source', 'Class', 'TestFold'});
for k = 1:K
    splits.(sprintf('ValidationInFold%d', k)) = validationRec(:, k);
end
writetable(splits, fullfile(cfg.outDir, 'recording_splits.csv'));

R = struct();
for t = 1:numel(tasks)
    y = tasks(t).y;
    cats = categories(y);
    yhat = y;
    foldAcc = zeros(K, 1);
    history = cell(K, 1);

    for k = 1:K
        rng(cfg.seed + t*100 + k, 'twister');
        te = foldId == k;
        va = validationRec(recOf, k);
        tr = ~te & ~va;
        fprintf('    %s fold %d/%d | recordings: %d train, %d validation, %d test\n', ...
            tasks(t).short, k, K, nnz(recFold ~= k & ~validationRec(:,k)), ...
            nnz(validationRec(:,k)), nnz(recFold == k));

        % Fit one amplitude scale on the training windows to retain relative amplitudes.
        trainWave = wave(tr);
        energy = cellfun(@(w) mean(double(w).^2), trainWave);
        scale = sqrt(mean(energy));
        if scale < eps, scale = 1; end
        normalize = @(w) single(double(w)/scale);
        trainWave = cellfun(normalize, trainWave, 'UniformOutput', false);
        valWave = cellfun(normalize, wave(va), 'UniformOutput', false);
        testWave = cellfun(normalize, wave(te), 'UniformOutput', false);

        batchSize = min(cfg.miniBatch, nnz(tr));
        options = trainingOptions('adam', ...
            'MaxEpochs', cfg.maxEpochs, 'MiniBatchSize', batchSize, ...
            'InitialLearnRate', cfg.learnRate, 'Shuffle', 'every-epoch', ...
            'ValidationData', {valWave, y(va)}, ...
            'ValidationFrequency', max(1, floor(nnz(tr)/batchSize)), ...
            'OutputNetwork', 'last-iteration', ...
            'ExecutionEnvironment', cfg.execution, ...
            'Verbose', false, 'Plots', 'none');

        layers = waveformCNN(segPts, cats);
        [net, info] = trainNetwork(trainWave, y(tr), layers, options);
        pred = classify(net, testWave, 'MiniBatchSize', batchSize, ...
                        'ExecutionEnvironment', cfg.execution);
        yhat(te) = pred;
        foldAcc(k) = mean(pred == y(te));
        history{k} = table(repmat(k, numel(info.TrainingLoss), 1), ...
            (1:numel(info.TrainingLoss))', info.TrainingLoss(:), ...
            info.ValidationLoss(:), info.TrainingAccuracy(:), ...
            info.ValidationAccuracy(:), 'VariableNames', ...
            {'Fold', 'Iteration', 'TrainingLoss', 'ValidationLoss', ...
             'TrainingAccuracyPct', 'ValidationAccuracyPct'});
        fprintf('    Held-out test accuracy: %.2f%%\n', 100*foldAcc(k));
    end

    R(t).foldId = foldId;
    R(t).foldAcc = foldAcc;
    R(t).meanAcc = mean(foldAcc);
    R(t).stdAcc = std(foldAcc);
    R(t).yhat = yhat;
    R(t).M = computeMetrics(y, yhat, cats);
    R(t).history = vertcat(history{:});
    writetable(R(t).history, fullfile(cfg.outDir, ...
        sprintf('learning_curves_%s.csv', tasks(t).short)));
    plotLearningCurves(history, tasks(t), cfg.outDir);
end

%% ------------------------------------------------------------------------
%  7. PERFORMANCE EVALUATION, FIGURES AND MISCLASSIFIED SAMPLES
%  ------------------------------------------------------------------------
fprintf('\n[7] Performance evaluation (1D CNN) ...\n');
metCol = [0.00 0.35 0.65; 0.90 0.45 0.00; 0.08 0.52 0.22];   % bar colours
for t = 1:numel(tasks)
    y = tasks(t).y; cats = categories(y);
    Rm = R(t);
    M  = Rm.M;

    fprintf('\n  %s\n', tasks(t).name);
    fprintf('  Accuracy per fold : %s %%\n', sprintf('%.2f  ', 100*Rm.foldAcc));
    fprintf('  Mean +/- std      : %.2f +/- %.2f %%\n', 100*Rm.meanAcc, 100*Rm.stdAcc);
    fprintf('  %-20s %10s %10s %10s %8s\n', 'Class', 'Precision', 'Recall', 'F1', 'Support');
    for i = 1:numel(cats)
        fprintf('  %-20s %10.4f %10.4f %10.4f %8d\n', cats{i}, M.precision(i), ...
            M.recall(i), M.f1(i), M.support(i));
    end
    fprintf('  %-20s %10.4f %10.4f %10.4f %8d\n', 'Macro average', M.macroP, ...
        M.macroR, M.macroF1, sum(M.support));
    fprintf('  Confusion matrix (rows = true, cols = predicted):\n');
    disp(array2table(M.C, 'VariableNames', matlab.lang.makeValidName(cats), ...
        'RowNames', cats));

    % confusion matrix figure (counts; row summary = recall, column = precision)
    n   = numel(cats);
    fig = newFig(560 + 95*n, 500 + 80*n);
    pc  = prettyClass(cats);
    plotConfusion(fig, M.C, pc, sprintf('%s - 1D CNN, %d-fold CV (accuracy %.2f%%)', ...
        tasks(t).name, K, 100*M.accuracy));
    saveFig(fig, cfg.outDir, sprintf('fig07_confusion_%s', tasks(t).short));

    % precision / recall / F1 bar chart (values shown where < 100 %)
    V   = 100*[M.precision(:) M.recall(:) M.f1(:)];
    lo  = min(95, floor(min(V(:))) - 2);
    fig = newFig(1400, 680);
    ax  = axes(fig); hold(ax, 'on');
    b   = bar(ax, V, 0.85, 'EdgeColor', 'none');
    for k = 1:3, b(k).FaceColor = metCol(k, :); end
    for k = 1:3
        xe = b(k).XEndPoints;  ye = b(k).YEndPoints;
        for i = 1:numel(ye)
            if ye(i) < 99.995
                text(ax, xe(i), ye(i) + 0.15, sprintf('%.1f', ye(i)), 'FontSize', 12, ...
                    'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
            end
        end
    end
    set(ax, 'XTick', 1:n, 'XTickLabel', pc, 'XTickLabelRotation', 20*(n > 4));
    ylim(ax, [lo 101.8]); grid(ax, 'on'); ylabel(ax, 'Score (%)');
    legend(ax, {'Precision', 'Recall', 'F1-score'}, 'Location', 'northoutside', ...
           'Orientation', 'horizontal');
    title(ax, sprintf('%s - per-class metrics (1D CNN), macro-F1 = %.4f', tasks(t).name, M.macroF1));
    saveFig(fig, cfg.outDir, sprintf('fig08_prf_%s', tasks(t).short));

    % misclassified samples
    mis = find(Rm.yhat ~= y);
    misTab = table(mis, recSrc(recOf(mis)), recOf(mis), segOf(mis), R(t).foldId(mis), ...
        cellstr(y(mis)), cellstr(Rm.yhat(mis)), 'VariableNames', ...
        {'SampleIdx', 'Source', 'Recording', 'Segment', 'Fold', 'TrueClass', 'PredictedClass'});
    writetable(misTab, fullfile(cfg.outDir, sprintf('misclassified_%s.csv', tasks(t).short)));
    fprintf('  Misclassified samples: %d of %d\n', numel(mis), numel(y));
    if ~isempty(mis), disp(misTab); end
    R(t).mis = misTab;
end

% Held-out CNN accuracy per outer fold
fig = newFig(1500, 680);
tl = tiledlayout(fig, 1, numel(tasks), 'TileSpacing', 'compact');
for t = 1:numel(tasks)
    ax = nexttile(tl);
    bar(ax, 1:K, 100*R(t).foldAcc, 'FaceColor', metCol(1, :));
    ylim(ax, [0 100]);
    xticks(ax, 1:K);
    grid(ax, 'on');
    xlabel(ax, 'Test fold');
    ylabel(ax, 'Window accuracy (%)');
    title(ax, tasks(t).name);
end
saveFig(fig, cfg.outDir, 'fig09_fold_accuracy');

% t-SNE embedding, misclassified samples (main classifier) circled
rng(cfg.seed, 'twister');
perp = max(2, min(30, floor((nSmp - 1)/3)));
Yt = tsne(Xz, 'Perplexity', perp, 'Standardize', false);
misT1 = R(1).yhat ~= Y4;
misT2 = R(2).yhat ~= Y7;
fig = newFig(1600, 720);
tl  = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
ax = nexttile(tl);
scatterClasses(ax, Yt, Y4, cls4, misT1, arrayfun(@(i) sprintf('#%d', i), find(misT1), 'UniformOutput', false));
xlabel(ax, 't-SNE dimension 1'); ylabel(ax, 't-SNE dimension 2');
title(ax, '(a) Task-1: 4 working conditions');
ax = nexttile(tl);
scatterClasses(ax, Yt, Y7, cls7, misT2, arrayfun(@(i) sprintf('#%d', i), find(misT2), 'UniformOutput', false));
xlabel(ax, 't-SNE dimension 1'); ylabel(ax, 't-SNE dimension 2');
title(ax, '(b) Task-2: condition + operating state');
title(tl, 't-SNE embedding of the features (black ring = misclassified by 1D CNN)', ...
      'FontSize', 18, 'FontWeight', 'bold');
saveFig(fig, cfg.outDir, 'fig10_tsne');

% Held-out accuracy as percentages
foldTab = table((1:K)', 100*R(1).foldAcc, 100*R(2).foldAcc, ...
    'VariableNames', {'Fold', 'Task1_CNN', 'Task2_CNN'});
writetable(foldTab, fullfile(cfg.outDir, 'fold_accuracy.csv'));

setPlotStyle(false);                      % restore MATLAB default styling

%% ------------------------------------------------------------------------
%  8. SAVE RESULTS
%  ------------------------------------------------------------------------
out.dataset.file        = cfg.dataFile;
out.dataset.fs_Hz       = fs;
out.dataset.classes     = dsSummary;
out.dataset.nRecordings = nRec;
out.dataset.nSamples    = nSmp;
out.dataset.segmentPts  = segPts;
out.dataset.sources     = unique(recSrc);
out.features.names      = featNames;
out.features.fisherTask2 = fisher7(:)';
out.features.fisherTask1 = fisher4(:)';
out.features.top15Task2 = featNames(ord7(1:nTop));
out.pcaExplained        = expl(1:min(5, numel(expl)))';
out.config              = cfg;
out.nFolds              = K;
for t = 1:numel(tasks)
    out.tasks(t).name    = tasks(t).name;
    out.tasks(t).classes = categories(tasks(t).y)';
    M = R(t).M;
    out.tasks(t).classifier = '1D CNN';
    out.tasks(t).foldAccuracy = R(t).foldAcc';
    out.tasks(t).meanFoldAccuracy = R(t).meanAcc;
    out.tasks(t).stdFoldAccuracy = R(t).stdAcc;
    out.tasks(t).metrics = M;
    out.tasks(t).learningCurvesCSV = sprintf('learning_curves_%s.csv', tasks(t).short);
    m = R(t).mis;
    out.tasks(t).misclassified = table2struct(m)';
end
out.runtimeSec = toc(tStart);
save(fullfile(cfg.outDir, 'results.mat'), 'out', 'X', 'featNames', 'Y4', 'Y7', 'R', 'cfg', 'splits', 'recOf', 'segOf');
try
    js = jsonencode(out, 'PrettyPrint', true);
catch
    js = jsonencode(out);
end
fid = fopen(fullfile(cfg.outDir, 'results.json'), 'w'); fprintf(fid, '%s', js); fclose(fid);

fprintf('\n=====================================================\n');
fprintf(' FINAL SUMMARY  (%d-fold CV, mean +/- std accuracy)\n', K);
for t = 1:numel(tasks)
    fprintf('  %s\n', tasks(t).name);
    fprintf('     1D CNN: %6.2f +/- %5.2f %%   macro-F1 = %.4f\n', ...
        100*R(t).meanAcc, 100*R(t).stdAcc, R(t).M.macroF1);
end
fprintf(' Results saved in: %s\n', cfg.outDir);
fprintf(' Total run time  : %.1f s\n', toc(tStart));
fprintf('=====================================================\n');
diary off;


%% ========================================================================
%  LOCAL FUNCTIONS
%  ========================================================================

function [f, names, P, fP] = extractFeatures(x, fs, cfg)
% Extract 36 time, AE-parameter, envelope and spectral features from one
% AE signal x sampled at fs. Also returns its Welch PSD (P, fP).
x   = double(x(:));
x   = x - mean(x);                         % DC removal
N   = numel(x);
Tms = N/fs*1e3;                            % signal duration [ms]
e   = eps;

% ---- time-domain statistics ----
rmsv  = sqrt(mean(x.^2)) + e;
mav   = mean(abs(x)) + e;
pk    = max(abs(x)) + e;
kurt  = mean(x.^4)/rmsv^4;
skew  = mean(x.^3)/rmsv^3;
crest = pk/rmsv;
shapeF = rmsv/mav;
impF  = pk/mav;
marF  = pk/(mean(sqrt(abs(x)))^2 + e);
zcr   = sum(x(1:end-1).*x(2:end) < 0)/Tms;          % zero crossings per ms

% ---- Hilbert envelope and AE parameters ----
env    = abs(hilbert(x));
thr    = cfg.hitThrFactor*median(env) + e;          % adaptive hit threshold
counts = sum(x(1:end-1) < thr & x(2:end) >= thr)/Tms;   % AE counts per ms
[hitRate, hitDur, hitRise, hitDecay, hitAmp, duty] = aeHits(env, thr, fs, cfg.hdtSec);
envKurt = mean((env - mean(env)).^4)/(var(env, 1)^2 + e);
envCV   = std(env)/(mean(env) + e);

% ---- spectral features (Welch PSD, Hann window, 50 % overlap) ----
nfft = min(cfg.nfft, 2^floor(log2(N)));
[P, fP] = pwelch(x, hann(nfft), floor(nfft/2), nfft, fs);
p    = P/max(sum(P), eps);
cen  = sum(fP.*p);
spr  = sqrt(sum(((fP - cen).^2).*p));
ent  = -sum(p.*log2(p + e))/log2(numel(p));
flat = exp(mean(log(P + e)))/(mean(P) + e);
[~, im] = max(P);  pkf = fP(im);
iRoll = find(cumsum(p) >= 0.85, 1, 'first');
ro = 0;
if ~isempty(iRoll), ro = fP(iRoll); end
be   = cfg.bandEdges;  nb = numel(be) - 1;  ber = zeros(1, nb);
for b = 1:nb
    if b < nb, m = fP >= be(b) & fP < be(b+1); else, m = fP >= be(b) & fP <= be(b+1); end
    ber(b) = sum(p(m));
end

% ---- envelope spectrum (modulation content) ----
ebe = cfg.envBandEdges;  envBer = zeros(1, numel(ebe) - 1);  envPk = 0;
D   = max(1, round(fs/cfg.envFs));
eD  = resample(env - mean(env), 1, D);
if numel(eD) >= 256
    nfe = min(2048, 2^floor(log2(numel(eD))));
    [PE, fE] = pwelch(eD, hann(nfe), floor(nfe/2), nfe, fs/D);
    pe = PE/(sum(PE) + e);
    for b = 1:numel(ebe) - 1
        envBer(b) = sum(pe(fE >= ebe(b) & fE < ebe(b+1)));
    end
    m = fE >= ebe(1) & fE <= ebe(end);  fm = fE(m);  [~, i] = max(PE(m));
    if ~isempty(i), envPk = fm(i); end
end

f = [20*log10(rmsv), 20*log10(pk), crest, shapeF, impF, marF, kurt, skew, zcr, ...
     counts, hitRate, hitDur, hitRise, hitDecay, hitAmp, duty, ...
     envKurt, envCV, ...
     cen/1e3, spr/1e3, ent, flat, pkf/1e3, ro/1e3, ...
     ber, envBer, envPk];

bandNames = arrayfun(@(b) sprintf('BER_%g_%gkHz', be(b)/1e3, be(b+1)/1e3), 1:nb, ...
                     'UniformOutput', false);
envNames  = arrayfun(@(b) sprintf('EnvBER_%g_%gHz', ebe(b), ebe(b+1)), 1:numel(ebe)-1, ...
                     'UniformOutput', false);
names = [{'RMS_dB','Peak_dB','CrestFactor','ShapeFactor','ImpulseFactor', ...
          'MarginFactor','Kurtosis','Skewness','ZeroCross_per_ms', ...
          'AE_Counts_per_ms','AE_HitRate_per_ms','AE_HitDuration_us', ...
          'AE_RiseTime_us','AE_DecayTime_us','AE_HitAmp_dB','AE_DutyCycle', ...
          'Env_Kurtosis','Env_CV', ...
          'SpecCentroid_kHz','SpecSpread_kHz','SpecEntropy','SpecFlatness', ...
          'PeakFreq_kHz','Rolloff85_kHz'}, bandNames, envNames, {'EnvPeakFreq_Hz'}];
end

function [rate, dur, rise, decay, amp, duty] = aeHits(env, thr, fs, hdt)
% Classical AE hit parameters from the envelope: a hit starts when the
% envelope crosses the threshold and ends when it stays below it for longer
% than the hit definition time (HDT).
N = numel(env);  Tms = N/fs*1e3;
a = env(:) > thr;
duty = mean(a);
rate = 0; dur = 0; rise = 0; decay = 0; amp = 0;
if ~any(a), return; end
d  = diff([0; a; 0]);
st = find(d == 1);  en = find(d == -1) - 1;
hdtS = max(1, round(hdt*fs));
if numel(st) > 1                                     % merge close bursts
    brk = find(st(2:end) - en(1:end-1) > hdtS);
    st  = st([1; brk + 1]);
    en  = en([brk; numel(en)]);
end
nh = numel(st);  pkI = zeros(nh, 1);  pkV = zeros(nh, 1);
for h = 1:nh
    [pkV(h), j] = max(env(st(h):en(h)));
    pkI(h) = st(h) + j - 1;
end
rate  = nh/Tms;                                      % hits per ms
dur   = mean(en - st + 1)/fs*1e6;                    % us
rise  = mean(pkI - st)/fs*1e6;                       % us
decay = mean(en - pkI)/fs*1e6;                       % us
amp   = mean(20*log10(pkV/thr));                     % dB above threshold
end

function [fold, validation] = recordingSplits(labels, classes, K, valFraction)
% Stratify on condition/state so the same split serves both tasks.
fold = zeros(numel(labels), 1);
validation = false(numel(labels), K);
for c = 1:numel(classes)
    idx = find(strcmp(labels, classes{c}));
    idx = idx(randperm(numel(idx)));
    fold(idx) = mod((0:numel(idx)-1)', K) + 1;
    for k = 1:K
        candidates = idx(fold(idx) ~= k);
        nVal = min(numel(candidates)-1, max(1, round(valFraction*numel(candidates))));
        validation(candidates(randperm(numel(candidates), nVal)), k) = true;
    end
end
end

function layers = waveformCNN(windowLength, classes)
% Learn temporal filters at the original sampling rate, then pool over time.
layers = [
    sequenceInputLayer(1, 'MinLength', windowLength, 'Normalization', 'none')
    convolution1dLayer(31, 16, 'Padding', 'same', 'Stride', 2)
    batchNormalizationLayer
    reluLayer
    maxPooling1dLayer(4, 'Stride', 4)
    convolution1dLayer(15, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling1dLayer(4, 'Stride', 4)
    convolution1dLayer(7, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    globalAveragePooling1dLayer
    dropoutLayer(0.25)
    fullyConnectedLayer(numel(classes))
    softmaxLayer
    classificationLayer('Classes', categorical(classes, classes))
];
end

function plotLearningCurves(history, task, outDir)
% Training points are minibatch metrics. Validation points use the full
% validation subset. Each row in the figure corresponds to one outer fold.
nFolds = numel(history);
fig = newFig(1500, max(520, 330*nFolds));
tl = tiledlayout(fig, nFolds, 2, 'TileSpacing', 'compact');
for k = 1:nFolds
    h = history{k};
    ax = nexttile(tl);
    drawLearningCurve(ax, h.Iteration, h.TrainingLoss, h.ValidationLoss, ...
        sprintf('Fold %d loss', k), 'Cross-entropy');
    ax = nexttile(tl);
    drawLearningCurve(ax, h.Iteration, h.TrainingAccuracyPct, ...
        h.ValidationAccuracyPct, sprintf('Fold %d accuracy', k), 'Accuracy (%)');
    ylim(ax, [0 100]);
end
title(tl, sprintf('%s - 1D CNN learning curves', task.name));
xlabel(tl, 'Training iteration');
saveFig(fig, outDir, sprintf('fig11_learning_curves_%s', task.short));
end

function drawLearningCurve(ax, iteration, training, validation, ttl, yLabel)
hold(ax, 'on');
i = isfinite(training);
plot(ax, iteration(i), training(i), '-', 'Color', [0.00 0.35 0.65]);
i = isfinite(validation);
plot(ax, iteration(i), validation(i), '-o', 'Color', [0.85 0.33 0.10], ...
    'MarkerSize', 4);
legend(ax, {'Training minibatch', 'Validation recordings'}, 'Location', 'best');
grid(ax, 'on');
title(ax, ttl);
ylabel(ax, yLabel);
end

function M = computeMetrics(y, yhat, cats)
% Confusion matrix and per-class / macro precision, recall and F1-score.
C = confusionmat(cellstr(y), cellstr(yhat), 'Order', cats);
tp = diag(C)';
colS = sum(C, 1);  rowS = sum(C, 2)';
prec = tp./colS;  prec(colS == 0) = 0;
rec  = tp./rowS;  rec(rowS == 0) = 0;
f1   = 2*prec.*rec./(prec + rec);  f1(~isfinite(f1)) = 0;
M = struct('C', C, 'precision', prec, 'recall', rec, 'f1', f1, 'support', rowS, ...
           'accuracy', sum(tp)/sum(C(:)), 'macroP', mean(prec), 'macroR', mean(rec), ...
           'macroF1', mean(f1));
end

function F = fisherScore(X, y)
% Fisher score of every feature: between-class over within-class variance.
cats = categories(y);  mu = mean(X, 1);  num = 0;  den = 0;
for c = 1:numel(cats)
    Xc = X(y == cats{c}, :);  nc = size(Xc, 1);
    num = num + nc*(mean(Xc, 1) - mu).^2;
    den = den + nc*var(Xc, 1, 1);
end
F = num./(den + eps);
end

function [sig, src] = collectSignals(v, path, minLen)
% Recursively collect every long numeric vector (one AE recording) from the
% loaded .mat structure, remembering the field path it came from.
sig = {};  src = {};
if isstruct(v)
    fn = fieldnames(v);
    lblF = fn(ismember(lower(string(fn)), {'label','labels','class','classname', ...
                                   'condition','name','type','state','fault'}));
    for e = 1:numel(v)
        p = path;
        if ~isempty(lblF)
            lv = v(e).(lblF{1});
            if ischar(lv) || isstring(lv), p = [path '.' char(lv)]; end
        end
        for i = 1:numel(fn)
            [s2, n2] = collectSignals(v(e).(fn{i}), [p '.' fn{i}], minLen);
            sig = [sig; s2];  src = [src; n2];  %#ok<AGROW>
        end
    end
elseif iscell(v)
    for i = 1:numel(v)
        [s2, n2] = collectSignals(v{i}, path, minLen);
        sig = [sig; s2];  src = [src; n2];  %#ok<AGROW>
    end
elseif istable(v)
    vn = v.Properties.VariableNames;
    for i = 1:numel(vn)
        [s2, n2] = collectSignals(v.(vn{i}), [path '.' vn{i}], minLen);
        sig = [sig; s2];  src = [src; n2];  %#ok<AGROW>
    end
elseif isnumeric(v) && isreal(v) && numel(v) >= minLen
    if isvector(v)
        sig = {v(:)};
    else
        v = reshape(v, size(v, 1), []);
        if size(v, 1) >= size(v, 2)            % columns are recordings
            sig = arrayfun(@(j) v(:, j), (1:size(v, 2))', 'UniformOutput', false);
        else                                   % rows are recordings
            sig = arrayfun(@(j) v(j, :).', (1:size(v, 1))', 'UniformOutput', false);
        end
    end
    src = repmat({path}, numel(sig), 1);
end
end

function lab = mapName(p, manualMap)
% Map a variable / field path (e.g. '.data.Bearing_Fault_IDLE') to one of
% the canonical class names. Works with full names and common abbreviations.
lab = '';
lv  = strsplit(p, '.');  lv = lv(~cellfun(@isempty, lv));
for i = 1:size(manualMap, 1)
    if any(strcmpi(lv, manualMap{i, 1})), lab = manualMap{i, 2}; return; end
end
cond = '';  idle = false;
for i = numel(lv):-1:1                       % most specific level first
    tok = regexp(lower(lv{i}), '[a-z]+', 'match');
    if isempty(tok), continue; end
    s   = [tok{:}];
    % IDLE state: 'idle' in the name, or a trailing 'i' as used in this
    % dataset (normali, bearing_faulti, gear_faulti)
    if any(contains(tok, 'idle')) || contains(s, 'noload') || contains(s, 'without') || ...
       any(~cellfun(@isempty, regexp(tok, '^(normal|fault|faults|bearing|gear|tool)i$', 'once')))
        idle = true;
    end
    if ~isempty(cond), continue; end
    if contains(s, 'tool'),              cond = 'Tool_Fault';
    elseif contains(s, 'bear'),          cond = 'Bearing_Fault';
    elseif contains(s, 'gear'),          cond = 'Gear_Fault';
    elseif ~contains(s, 'abnormal') && (contains(s, 'normal') || contains(s, 'health'))
        cond = 'Normal';
    else                                 % abbreviations: N, NI, TF, BF, BFI, GF, GFI
        for k = 1:numel(tok)
            switch tok{k}
                case {'n','nor','norm'},  cond = 'Normal';
                case {'ni'},              cond = 'Normal'; idle = true;
                case {'tf'},              cond = 'Tool_Fault';
                case {'bf'},              cond = 'Bearing_Fault';
                case {'bfi'},             cond = 'Bearing_Fault'; idle = true;
                case {'gf'},              cond = 'Gear_Fault';
                case {'gfi'},             cond = 'Gear_Fault'; idle = true;
            end
            if ~isempty(cond), break; end
        end
    end
end
if isempty(cond), return; end
if idle, lab = [cond '_Idle']; else, lab = cond; end
end

function lab = findLabels(S, n)
% Fallback: look for a label vector of length n in the .mat file.
lab = {};
cand = {};
fn = fieldnames(S);
for i = 1:numel(fn)
    v = S.(fn{i});  cand{end+1} = v;  %#ok<AGROW>
    if isstruct(v) && isscalar(v)
        f2 = fieldnames(v);
        for j = 1:numel(f2), cand{end+1} = v.(f2{j}); end  %#ok<AGROW>
    end
end
order7 = {'Normal','Normal_Idle','Tool_Fault','Bearing_Fault', ...
          'Bearing_Fault_Idle','Gear_Fault','Gear_Fault_Idle'};
for i = 1:numel(cand)
    v = cand{i};
    if ~(iscategorical(v) || iscellstr(v) || isstring(v) || isnumeric(v)), continue; end
    if ~isvector(v) || numel(v) ~= n, continue; end
    u = unique(v(:));
    if numel(u) < 2 || numel(u) > 8, continue; end
    if isnumeric(v)
        if numel(u) > numel(order7), continue; end
        [~, rk] = ismember(v(:), u);
        lab = order7(rk)';
        warning(['Numeric labels found: assumed order Normal, Normal IDLE, Tool, ' ...
                 'Bearing, Bearing IDLE, Gear, Gear IDLE. Check cfg.manualMap.']);
        return;
    else
        s = cellstr(string(v(:)));
        l = cellfun(@(q) mapName(q, {}), s, 'UniformOutput', false);
        if all(~cellfun(@isempty, l)), lab = l; return; end
    end
end
end

function printTree(v, name, depth, maxDepth)
% Print the structure of the loaded .mat variables (for checking).
fprintf('%s%s : %s [%s]\n', repmat(' ', 1, 2*depth), name, class(v), ...
        strjoin(arrayfun(@num2str, size(v), 'UniformOutput', false), 'x'));
if depth >= maxDepth, return; end
if isstruct(v) && ~isempty(v)
    fn = fieldnames(v);
    for i = 1:min(numel(fn), 20), printTree(v(1).(fn{i}), fn{i}, depth + 1, maxDepth); end
elseif iscell(v) && ~isempty(v)
    printTree(v{1}, [name '{1}'], depth + 1, maxDepth);
end
end

function plotConfusion(fig, C, labels, ttl)
% Confusion matrix with bold text: counts in the grid, recall (row summary)
% in the right column and precision (column summary) in the bottom row.
n = size(C, 1);  ax = axes(fig);  hold(ax, 'on');
blue = [0.00 0.35 0.65];  red = [0.82 0.10 0.15];  edge = [0.65 0.65 0.65];
rowS = sum(C, 2);  colS = sum(C, 1);  s0 = n + 1.15;   % summary position
for i = 1:n
    for j = 1:n
        v = C(i, j);  p = v/max(rowS(i), 1);
        if v == 0
            fc = [1 1 1];
        elseif i == j
            fc = 1 - (1 - blue)*(0.35 + 0.65*p);
        else
            fc = 1 - (1 - red)*(0.25 + 0.75*p);
        end
        rectangle(ax, 'Position', [j-0.5 i-0.5 1 1], 'FaceColor', fc, 'EdgeColor', edge, 'LineWidth', 1);
        if v > 0
            tc = [1 1 1];  if mean(fc) > 0.6, tc = [0.1 0.1 0.1]; end
            text(ax, j, i, sprintf('%d', v), 'HorizontalAlignment', 'center', ...
                'FontSize', 20, 'FontWeight', 'bold', 'Color', tc);
        end
    end
end
summ = {diag(C)'./max(rowS', 1), diag(C)'./max(colS, 1)};   % recall, precision
for k = 1:2
    for i = 1:n
        v  = summ{k}(i);
        fc = 1 - (1 - blue)*(0.25 + 0.75*v^8);
        if v < 0.9999, fc = 1 - (1 - red)*0.25; end
        if k == 1, pos = [s0-0.55 i-0.5 1.1 1]; xy = [s0 i]; else, pos = [i-0.5 s0-0.55 1 1.1]; xy = [i s0]; end
        rectangle(ax, 'Position', pos, 'FaceColor', fc, 'EdgeColor', edge, 'LineWidth', 1);
        tc = [1 1 1];  if mean(fc) > 0.6, tc = [0.1 0.1 0.1]; end
        text(ax, xy(1), xy(2), sprintf('%.1f%%', 100*v), 'HorizontalAlignment', 'center', ...
            'FontSize', 15, 'FontWeight', 'bold', 'Color', tc);
    end
end
set(ax, 'YDir', 'reverse', 'XTick', [1:n s0], 'XTickLabel', [labels(:)' {'Recall'}], ...
    'YTick', [1:n s0], 'YTickLabel', [labels(:)' {'Precision'}], 'TickLength', [0 0], ...
    'FontSize', 15, 'FontWeight', 'bold', 'Box', 'off', 'DataAspectRatio', [1 1 1], ...
    'XTickLabelRotation', 30*(n > 4), 'TickLabelInterpreter', 'none');
xlim(ax, [0.5 s0 + 0.6]);  ylim(ax, [0.5 s0 + 0.6]);
try, ax.XRuler.Axle.Visible = 'off'; ax.YRuler.Axle.Visible = 'off'; catch, end
xlabel(ax, 'Predicted class', 'FontWeight', 'bold');
ylabel(ax, 'True class', 'FontWeight', 'bold');
title(ax, ttl, 'FontWeight', 'bold');
end

function setPlotStyle(on)
% Large, bold, consistent default styling for every figure (on = true),
% or restore MATLAB's factory defaults (on = false).
props = {'defaultAxesFontName', 'Arial'; 'defaultAxesFontSize', 14; ...
         'defaultAxesFontWeight', 'bold'; 'defaultAxesLineWidth', 1.3; ...
         'defaultAxesTitleFontSizeMultiplier', 1.15; ...
         'defaultAxesLabelFontSizeMultiplier', 1.05; 'defaultAxesGridAlpha', 0.2; ...
         'defaultAxesBox', 'on'; 'defaultAxesXColor', [0.1 0.1 0.1]; ...
         'defaultAxesYColor', [0.1 0.1 0.1]; 'defaultTextFontName', 'Arial'; ...
         'defaultTextFontWeight', 'bold'; 'defaultLegendFontSize', 12.5; ...
         'defaultLegendFontWeight', 'bold'; 'defaultLineLineWidth', 1.5};
for i = 1:size(props, 1)
    try
        if on, set(groot, props{i, 1}, props{i, 2}); else, set(groot, props{i, 1}, 'remove'); end
    catch
    end
end
end

function fig = newFig(w, h)
% White, off-screen figure of a fixed pixel size (not limited by the screen).
fig = figure('Color', 'w', 'Visible', 'off', 'Units', 'pixels', 'Position', [40 40 w h]);
end

function scatterClasses(ax, P, y, cls, mis, misTxt)
% 2-D scatter: one colour + marker per class, misclassified samples ringed.
hold(ax, 'on');
pal = classColors(cls);  lab = prettyClass(cls);
h = gobjects(numel(cls), 1);
for c = 1:numel(cls)
    m = y == cls{c};
    mk = 'o';
    if endsWith(cls{c}, '_Idle'), mk = '^'; elseif startsWith(cls{c}, 'Tool'), mk = 'd'; end
    h(c) = scatter(ax, P(m, 1), P(m, 2), 80, pal(c, :), mk, 'filled', ...
        'MarkerFaceAlpha', 1, 'MarkerEdgeColor', 'none');
end
lg = lab;
if any(mis)
    h(end+1) = plot(ax, P(mis, 1), P(mis, 2), 'o', 'MarkerSize', 22, 'LineWidth', 3, 'Color', 'k');
    lg{end+1} = 'Misclassified';
    idx = find(mis);
    for i = 1:numel(idx)
        text(ax, P(idx(i), 1), P(idx(i), 2), ['    ' misTxt{i}], 'FontSize', 14, ...
            'FontWeight', 'bold', 'VerticalAlignment', 'top');
    end
end
legend(ax, h, lg, 'Location', 'eastoutside');
grid(ax, 'on');
pad = max(0.04*(max(P) - min(P)), 1e-8);               % fill the panel: tight limits
xlim(ax, [min(P(:, 1)) - pad(1), max(P(:, 1)) + pad(1)]);
ylim(ax, [min(P(:, 2)) - pad(2), max(P(:, 2)) + pad(2)]);
end

function out = prettyClass(names)
% 'Bearing_Fault_Idle' -> 'Bearing fault (idle)'
out = cell(size(names));
for i = 1:numel(names)
    s = regexprep(names{i}, '_Idle$', '');  s = lower(strrep(s, '_', ' '));
    s(1) = upper(s(1));
    if endsWith(names{i}, '_Idle'), s = [s ' (idle)']; end
    out{i} = s;
end
end

function out = shortClass(names)
% 'Bearing_Fault_Idle' -> 'Bearing-I'
out = regexprep(regexprep(names, '_Fault', ''), '_Idle$', '-I');
end

function out = prettyFeat(names)
% 'AE_HitRate_per_ms' -> 'AE Hit Rate (per ms)', 'BER_0_25kHz' -> 'Band energy 0-25 kHz'
out = cell(size(names));
for i = 1:numel(names)
    s = names{i};
    t1 = regexp(s, '^EnvBER_(\d+)_(\d+)Hz$', 'tokens', 'once');
    t2 = regexp(s, '^BER_(\d+)_(\d+)kHz$', 'tokens', 'once');
    if ~isempty(t1)
        s = sprintf('Envelope energy %s-%s Hz', t1{1}, t1{2});
    elseif ~isempty(t2)
        s = sprintf('Band energy %s-%s kHz', t2{1}, t2{2});
    else
        unit = '';
        if endsWith(s, '_per_ms'), unit = ' (per ms)'; s = s(1:end-7);
        elseif endsWith(s, '_kHz'), unit = ' (kHz)'; s = s(1:end-4);
        elseif endsWith(s, '_Hz'),  unit = ' (Hz)';  s = s(1:end-3);
        elseif endsWith(s, '_us'),  unit = [' (' char(181) 's)']; s = s(1:end-3);
        elseif endsWith(s, '_dB'),  unit = ' (dB)';  s = s(1:end-3);
        end
        s = regexprep(s, '([a-z])([A-Z])', '$1 $2');   % CamelCase -> words
        s = [strrep(s, '_', ' ') unit];
    end
    out{i} = s;
end
end

function col = classColors(names)
% Distinct colours: one hue family per condition, second shade for IDLE.
map = containers.Map( ...
    {'Normal', 'Normal_Idle', 'Tool_Fault', 'Tool_Fault_Idle', 'Bearing_Fault', ...
     'Bearing_Fault_Idle', 'Gear_Fault', 'Gear_Fault_Idle'}, ...
    {[0.00 0.30 0.62], [0.00 0.62 0.90], [0.82 0.10 0.15], [0.90 0.35 0.55], ...
     [0.90 0.42 0.00], [0.85 0.65 0.00], [0.08 0.52 0.22], [0.45 0.70 0.00]});
col = zeros(numel(names), 3);
for i = 1:numel(names)
    if isKey(map, names{i}), col(i, :) = map(names{i}); else, col(i, :) = [0.5 0.5 0.5]; end
end
end

function saveFig(fig, outDir, name)
% Save a figure as a high-resolution (300 dpi) PNG and close it.
fn = fullfile(outDir, [name '.png']);
try
    exportgraphics(fig, fn, 'Resolution', 300, 'BackgroundColor', 'white');
catch
    print(fig, fn, '-dpng', '-r300');
end
close(fig);
fprintf('    saved %s.png\n', name);
end
