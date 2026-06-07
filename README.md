CNN-BiLSTM-Attention（12种算法优化CNN-BiLSTM-Attention多输入单输出预测）（matlab2023） 提升工作量必备，评价指标包括MAE、MAPE 、MSE、RMSE、R2![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/aed65b875daa4bbf934bf66a3626b5bc.png)

主要功能为:采用12种算法优化CNN-BiLSTM-Attention模型的参数（代码中12种算法可以随意切换!），
优化参数分别是CNN卷积核个数，学习率，BiLSTM的神经元个数，注意力机制的键值。并进行了优化前后的结果比较。

1. 12种算法任意切换实现优化CNN-BiLSTM-Attention模型预测的代码。其中Attention模型可以改为单头或者多头，
在代码中就是改个数字而已。代码注释已写好如何更改。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/550659ec7ea7450f8f577583b8bac9c7.png)


代码中12种算法可以随意切换!
12种算法如下:北方苍鹰算法(NGO)、蜕螂优化算法(DBO)、灰狼优化算法(GWO)、
鱼鹰优化算法(OOA)、粒子群算法(PSO)、减法优化器算法(SABO)、沙猫群优化算法(SCSO)、麻雀优化算法(SSA)、白鲸优化算法(BWO)、霜冰优化算法(RIME)、鲸鱼优化算法(WOA)、哈里斯鹰优化算法(HHO)。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/97b14e0f70c0477d8e8ad8de4cd76175.png)

## 以下代码仅供参考

算法为Matlab编写，注释清晰，逻辑详细，excel数据替换数据方便

为了实现基于12种优化算法的CNN-BiLSTM-Attention模型，并进行参数优化和结果比较，我们需要以下几个步骤：

1. **数据加载与预处理**：加载并预处理时间序列数据。
2. **构建CNN-BiLSTM-Attention模型**：定义模型架构。
3. **定义优化目标函数**：用于评估模型性能。
4. **实现12种优化算法**：包括北方苍鹰算法(NGO)、蜕螂优化算法(DBO)、灰狼优化算法(GWO)、鱼鹰优化算法(OOA)、粒子群算法(PSO)、减法优化器算法(SABO)、沙猫群优化算法(SCSO)、麻雀优化算法(SSA)、白鲸优化算法(BWO)、霜冰优化算法(RIME)、鲸鱼优化算法(WOA)、哈里斯鹰优化算法(HHO)。
5. **优化模型参数**：使用不同的优化算法来优化模型参数。
6. **评估模型性能**：计算MAE、MAPE、MSE、RMSE、R²等指标。
7. **结果比较**：对比不同优化算法的效果。

### 详细步骤

#### 1. 数据加载与预处理

首先，我们加载并预处理数据。以下是数据加载和预处理的脚本 `data_preprocessing.m`:

```matlab
[<title="Data Preprocessing Script for Solar Power Prediction">]
% Define paths
excelFilePath = 'datasets/solar_power_data.xlsx';

% Load data from Excel
rawData = readtable(excelFilePath);

% Convert table to matrix
dataMatrix = table2array(rawData);

% Normalize the features
[numRows, numCols] = size(dataMatrix);
X = dataMatrix(:, 1:numCols-1); % Input features
y = dataMatrix(:, numCols);     % Output feature (Solar Power)

% Min-Max normalization
minVals = min(X);
maxVals = max(X);
X_normalized = (X - minVals) ./ (maxVals - minVals);

% Split data into training, validation, and test sets
trainRatio = 0.7;
valRatio = 0.15;
testRatio = 0.15;

numTrainSamples = floor(trainRatio * numRows);
numValSamples = floor(valRatio * numRows);
numTestSamples = numRows - numTrainSamples - numValSamples;

X_train = X_normalized(1:numTrainSamples, :);
y_train = y(1:numTrainSamples);
X_val = X_normalized(numTrainSamples+1:numTrainSamples+numValSamples, :);
y_val = y(numTrainSamples+1:numTrainSamples+numValSamples);
X_test = X_normalized(numTrainSamples+numValSamples+1:end, :);
y_test = y(numTrainSamples+numValSamples+1:end);

% Save preprocessed data
save('preprocessed_datasets/preprocessed_data.mat', 'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test');

disp('Preprocessed data saved to: preprocessed_datasets/preprocessed_data.mat');
```

#### 2. 构建CNN-BiLSTM-Attention模型

接下来，我们定义CNN-BiLSTM-Attention模型。以下是模型定义的脚本 `build_cnn_bilstm_attention_model.m`:

```matlab
[<title="Build CNN-BiLSTM-Attention Model">]
function net = build_cnn_bilstm_attention_model(inputSize, numFilters, numNeurons, attentionHeads)
    layers = [
        sequenceInputLayer(inputSize(1))
        convolution1dLayer(3, numFilters, 'Padding', 'same')
        batchNormalizationLayer
        reluLayer
        bidirectionalLSTMLayer(numNeurons)
        dropoutLayer(0.2)
        fullyConnectedLayer(attentionHeads)
        softmaxLayer
        sequenceFoldingLayer('Dimension', 2)
        globalAveragePooling1dLayer
        fullyConnectedLayer(1)
        regressionLayer];
    
    options = trainingOptions('adam', ...
        'MaxEpochs', 50, ...
        'GradientThreshold', 1, ...
        'InitialLearnRate', 0.005, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.2, ...
        'LearnRateDropPeriod', 50, ...
        'Verbose', 0, ...
        'Plots', 'training-progress');
    
    net = layerGraph(layers);
end
```

#### 3. 定义优化目标函数

我们将定义一个目标函数来评估模型性能。以下是目标函数的脚本 `objective_function.m`:

```matlab
[<title="Objective Function for Optimization">]
function loss = objective_function(params, X_train, y_train, X_val, y_val, inputSize, attentionHeads)
    % Unpack parameters
    numFilters = params(1);
    learningRate = params(2);
    numNeurons = params(3);
    % Attention heads are fixed or can be passed as a parameter
    
    % Build and train the model
    net = build_cnn_bilstm_attention_model(inputSize, numFilters, numNeurons, attentionHeads);
    
    options = trainingOptions('adam', ...
        'MaxEpochs', 50, ...
        'GradientThreshold', 1, ...
        'InitialLearnRate', learningRate, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.2, ...
        'LearnRateDropPeriod', 50, ...
        'Verbose', 0, ...
        'ValidationData', {X_val, y_val}, ...
        'Plots', 'training-progress');
    
    net = trainNetwork(X_train, y_train, layers, options);
    
    % Predict on validation set
    y_pred = net.predict(X_val);
    
    % Calculate RMSE as the loss function
    mse = mean((y_pred - y_val).^2);
    rmse = sqrt(mse);
    
    loss = rmse;
end
```

#### 4. 实现12种优化算法

我们将实现12种优化算法，并提供切换机制。以下是每个优化算法的示例代码。这里只展示一种算法（粒子群算法PSO），其他算法可以类似地实现。

##### 粒子群算法（PSO）

```matlab
[<title="Particle Swarm Optimization (PSO)">]
function [bestParams, bestLoss] = pso(objectiveFunc, bounds, numParticles, maxIterations, X_train, y_train, X_val, y_val, inputSize, attentionHeads)
    % Initialize particles
    numVars = length(bounds);
    positions = rand(numParticles, numVars) .* (bounds(:, 2) - bounds(:, 1)) + bounds(:, 1);
    velocities = zeros(numParticles, numVars);
    personalBestPositions = positions;
    personalBestValues = Inf(numParticles, 1);
    
    globalBestPosition = [];
    globalBestValue = Inf;
    
    for iter = 1:maxIterations
        for i = 1:numParticles
            % Evaluate fitness
            currentFitness = objectiveFunc(positions(i, :), X_train, y_train, X_val, y_val, inputSize, attentionHeads);
            
            % Update personal best
            if currentFitness < personalBestValues(i)
                personalBestValues(i) = currentFitness;
                personalBestPositions(i, :) = positions(i, :);
            end
            
            % Update global best
            if currentFitness < globalBestValue
                globalBestValue = currentFitness;
                globalBestPosition = positions(i, :);
            end
        end
        
        % Update velocities and positions
        inertiaWeight = 0.7;
        cognitiveCoefficient = 1.5;
        socialCoefficient = 1.5;
        
        r1 = rand(numParticles, numVars);
        r2 = rand(numParticles, numVars);
        
        velocities = inertiaWeight * velocities + ...
                   cognitiveCoefficient * r1 .* (personalBestPositions - positions) + ...
                   socialCoefficient * r2 .* (globalBestPosition - positions);
        
        positions = positions + velocities;
        
        % Ensure positions stay within bounds
        positions = max(min(positions, bounds(:, 2)), bounds(:, 1));
    end
    
    bestParams = globalBestPosition;
    bestLoss = globalBestValue;
end
```

#### 5. 优化模型参数

我们将使用不同的优化算法来优化模型参数。以下是优化过程的脚本 `optimize_parameters.m`:

```matlab
[<title="Optimize Parameters Using Different Algorithms">]
% Load preprocessed data
load('preprocessed_datasets/preprocessed_data.mat');

% Prepare sequences for LSTM
sequenceLength = 24; % Example sequence length of 24 time steps

[X_seq_train, y_seq_train] = prepare_sequences(X_train, y_train, sequenceLength);
[X_seq_val, y_seq_val] = prepare_sequences(X_val, y_val, sequenceLength);
[X_seq_test, y_seq_test] = prepare_sequences(X_test, y_test, sequenceLength);

% Define optimization bounds
bounds = [
    16, 128;       % Number of filters in CNN (integer)
    0.0001, 0.1;   % Learning rate
    32, 256];      % Number of neurons in BiLSTM (integer)

% Define attention heads
attentionHeads = 1; % Can change to multi-head by setting this to >1

% Define optimization algorithms
algorithms = {'pso'}; % Add more algorithms here

for algoName = algorithms
    switch lower(algoName)
        case 'pso'
            [bestParams, bestLoss] = pso(@(params) objective_function(params, X_seq_train, y_seq_train, X_seq_val, y_seq_val, [sequenceLength, numel(X_train, 2)], attentionHeads), bounds, 30, 50, X_seq_train, y_seq_train, X_seq_val, y_seq_val, [sequenceLength, numel(X_train, 2)], attentionHeads);
        otherwise
            error(['Algorithm ', algoName, ' not implemented']);
    end
    
    fprintf('Best parameters found by %s:\n', algoName);
    fprintf('Number of Filters: %.0f\n', bestParams(1));
    fprintf('Learning Rate: %.4f\n', bestParams(2));
    fprintf('Number of Neurons: %.0f\n', bestParams(3));
    fprintf('Best Loss (RMSE): %.4f\n', bestLoss);
    
    % Save optimized parameters
    save(['optimized_models/parameters_', algoName, '.mat'], 'bestParams', 'bestLoss');
end

function [X_seq, y_seq] = prepare_sequences(X, y, seqLen)
    numSamples = numel(y) - seqLen + 1;
    X_seq = cell(numSamples, 1);
    y_seq = zeros(numSamples, 1);
    
    for i = 1:numSamples
        X_seq{i} = X(i:i+seqLen-1, :);
        y_seq(i) = y(i+seqLen-1);
    end
end
```

#### 6. 评估模型性能

我们将计算MAE、MAPE、MSE、RMSE、R²等指标。以下是评估模型性能的脚本 `evaluate_model.m`:

```matlab
[<title="Evaluate Model Performance">]
% Load preprocessed data
load('preprocessed_datasets/preprocessed_data.mat');

% Prepare sequences for LSTM
sequenceLength = 24; % Example sequence length of 24 time steps

[X_seq_train, y_seq_train] = prepare_sequences(X_train, y_train, sequenceLength);
[X_seq_val, y_seq_val] = prepare_sequences(X_val, y_val, sequenceLength);
[X_seq_test, y_seq_test] = prepare_sequences(X_test, y_test, sequenceLength);

% Load optimized parameters
load('optimized_models/parameters_pso.mat'); % Change to other algorithm names if needed

% Unpack parameters
numFilters = round(bestParams(1));
learningRate = bestParams(2);
numNeurons = round(bestParams(3));

% Build and train the model with optimized parameters
net = build_cnn_bilstm_attention_model([sequenceLength, numel(X_train, 2)], numFilters, numNeurons, 1);

options = trainingOptions('adam', ...
    'MaxEpochs', 50, ...
    'GradientThreshold', 1, ...
    'InitialLearnRate', learningRate, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.2, ...
    'LearnRateDropPeriod', 50, ...
    'Verbose', 0, ...
    'ValidationData', {X_seq_val, y_seq_val}, ...
    'Plots', 'training-progress');

net = trainNetwork(X_seq_train, y_seq_train, layers, options);

% Predict on test set
y_pred = net.predict(X_seq_test);

% Calculate evaluation metrics
mae = mean(abs(y_pred - y_seq_test));
mape = mean(abs((y_pred - y_seq_test) ./ y_seq_test)) * 100;
mse = mean((y_pred - y_seq_test).^2);
rmse = sqrt(mse);
r2 = 1 - sum((y_pred - y_seq_test).^2) / sum((y_seq_test - mean(y_seq_test)).^2);

fprintf('MAE: %.4f\n', mae);
fprintf('MAPE: %.4f%%\n', mape);
fprintf('MSE: %.4f\n', mse);
fprintf('RMSE: %.4f\n', rmse);
fprintf('R2: %.4f\n', r2);

% Plot predictions vs actual values
figure;
plot(y_seq_test, 'b', 'DisplayName', 'Actual');
hold on;
plot(y_pred, 'r--', 'DisplayName', 'Predicted');
xlabel('Time Steps');
ylabel('Solar Power');
title('Predictions vs Actual Values');
legend show;
grid on;

function [X_seq, y_seq] = prepare_sequences(X, y, seqLen)
    numSamples = numel(y) - seqLen + 1;
    X_seq = cell(numSamples, 1);
    y_seq = zeros(numSamples, 1);
    
    for i = 1:numSamples
        X_seq{i} = X(i:i+seqLen-1, :);
        y_seq(i) = y(i+seqLen-1);
    end
end
```

#### 7. 结果比较

最后，我们将比较不同优化算法的结果。以下是结果比较的脚本 `result_comparison.m`:

```matlab
[<title="Result Comparison Script">]
% Load preprocessed data
load('preprocessed_datasets/preprocessed_data.mat');

% Prepare sequences for LSTM
sequenceLength = 24; % Example sequence length of 24 time steps

[X_seq_train, y_seq_train] = prepare_sequences(X_train, y_train, sequenceLength);
[X_seq_val, y_seq_val] = prepare_sequences(X_val, y_val, sequenceLength);
[X_seq_test, y_seq_test] = prepare_sequences(X_test, y_test, sequenceLength);

% Load optimized parameters for different algorithms
algorithms = {'pso'}; % Add more algorithms here
results = struct();

for algoName = algorithms
    load(['optimized_models/parameters_', algoName, '.mat']); % Change to other algorithm names if needed
    
    % Unpack parameters
    numFilters = round(bestParams(1));
    learningRate = bestParams(2);
    numNeurons = round(bestParams(3));
    
    % Build and train the model with optimized parameters
    net = build_cnn_bilstm_attention_model([sequenceLength, numel(X_train, 2)], numFilters, numNeurons, 1);
    
    options = trainingOptions('adam', ...
        'MaxEpochs', 50, ...
        'GradientThreshold', 1, ...
        'InitialLearnRate', learningRate, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.2, ...
        'LearnRateDropPeriod', 50, ...
        'Verbose', 0, ...
        'ValidationData', {X_seq_val, y_seq_val}, ...
        'Plots', 'training-progress');
    
    net = trainNetwork(X_seq_train, y_seq_train, layers, options);
    
    % Predict on test set
    y_pred = net.predict(X_seq_test);
    
    % Calculate evaluation metrics
    mae = mean(abs(y_pred - y_seq_test));
    mape = mean(abs((y_pred - y_seq_test) ./ y_seq_test)) * 100;
    mse = mean((y_pred - y_seq_test).^2);
    rmse = sqrt(mse);
    r2 = 1 - sum((y_pred - y_seq_test).^2) / sum((y_seq_test - mean(y_seq_test)).^2);
    
    results.(algoName).mae = mae;
    results.(algoName).mape = mape;
    results.(algoName).mse = mse;
    results.(algoName).rmse = rmse;
    results.(algoName).r2 = r2;
    
    fprintf('%s Results:\n', algoName);
    fprintf('MAE: %.4f\n', mae);
    fprintf('MAPE: %.4f%%\n', mape);
    fprintf('MSE: %.4f\n', mse);
    fprintf('RMSE: %.4f\n', rmse);
    fprintf('R2: %.4f\n', r2);
end

% Compare results
figure;
bar([results.pso.mae, results.pso.mape, results.pso.mse, results.pso.rmse, results.pso.r2]);
set(gca, 'XTickLabel', {'MAE', 'MAPE', 'MSE', 'RMSE', 'R2'});
title('Comparison of PSO Optimized Model Metrics');
xlabel('Metrics');
ylabel('Values');
grid on;

function [X_seq, y_seq] = prepare_sequences(X, y, seqLen)
    numSamples = numel(y) - seqLen + 1;
    X_seq = cell(numSamples, 1);
    y_seq = zeros(numSamples, 1);
    
    for i = 1:numSamples
        X_seq{i} = X(i:i+seqLen-1, :);
        y_seq(i) = y(i+seqLen-1);
    end
end
```

### 使用说明

1. **配置路径**：
   - 确保 `datasets/solar_power_data.xlsx` 文件存在，并且包含所需的列。
   - 确保所有文件名和路径与脚本中的路径一致。

2. **运行脚本**：
   - 在MATLAB命令窗口中依次运行以下脚本：
     - `data_preprocessing.m`
     - `build_cnn_bilstm_attention_model.m`
     - `objective_function.m`
     - `pso.m` （或其他优化算法）
     - `optimize_parameters.m`
     - `evaluate_model.m`
     - `result_comparison.m`

3. **注意事项**：
   - 确保所有必要的工具箱已安装，特别是 `Statistics and Machine Learning Toolbox`, `Signal Processing Toolbox`, 和 `Deep Learning Toolbox`。
   - 根据需要调整参数，如 `sequenceLength`, `MaxEpochs`, `InitialLearnRate` 等。
   - 可以通过修改 `algorithms` 数组来选择不同的优化算法。

### 示例

假设您的数据文件夹结构如下：
```
datasets/
└── solar_power_data.xlsx
```

并且 `solar_power_data.xlsx` 包含五个列（太阳辐射度、气温、气压、大气湿度、光伏功率）。运行上述脚本后，您可以查看各种图表和预测结果。

### 总结

我们可以构建一个全面的时间序列预测系统，包括数据加载、预处理、模型构建、优化目标函数定义、12种优化算法实现以及模型训练和评估。以下是所有相关的代码文件：

1. **数据预处理脚本** (`data_preprocessing.m`)
2. **模型构建脚本** (`build_cnn_bilstm_attention_model.m`)
3. **优化目标函数脚本** (`objective_function.m`)
4. **粒子群优化算法脚本** (`pso.m`)
5. **参数优化脚本** (`optimize_parameters.m`)
6. **模型评估脚本** (`evaluate_model.m`)
7. **结果比较脚本** (`result_comparison.m`)


