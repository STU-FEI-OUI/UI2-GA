
%% E1 - Porovnanie SVM a MLP
% Robot Execution Failures, dataset LP1
% 30 statistickych priznakov
% SVM: RBF jadro
% MLP: 32 neuronov v skrytej vrstve

clear; clc; close all;
rng(42);

%% 1. Nacitanie datasetu

filename = 'lp1.data';

if ~isfile(filename)
    error('Subor lp1.data sa nenasiel.');
end

[signals, labels] = loadRobotData(filename);

N = size(signals, 3);
Y = categorical(labels);

fprintf('Pocet sekvencii: %d\n', N);
fprintf('Pocet tried: %d\n', numel(categories(Y)));

disp(table(categories(Y), countcats(Y), ...
    'VariableNames', {'Trieda','Pocet'}));

%% 2. Extrakcia 30 priznakov

% signals: 15 x 6 x N
% X: N x 30

X = zeros(N, 30);

for i = 1:N
    S = signals(:,:,i);

    mu = mean(S, 1);
    sd = std(S, 0, 1);
    rmsVal = sqrt(mean(S.^2, 1));
    maxVal = max(abs(S), [], 1);
    energy = sum(S.^2, 1);

    X(i,:) = [mu, sd, rmsVal, maxVal, energy];
end

fprintf('Rozmer matice priznakov: %d x %d\n', ...
    size(X,1), size(X,2));

%% 3. Rozdelenie dat 80:20

cv = cvpartition(Y, 'HoldOut', 0.20);

idxTrain = training(cv);
idxTest = test(cv);

Xtrain = X(idxTrain,:);
Xtest = X(idxTest,:);

Ytrain = Y(idxTrain);
Ytest = Y(idxTest);

%% 4. Standardizacia priznakov

% Parametre sa pocitaju iba z trenovacich dat.

muTrain = mean(Xtrain, 1);
sigmaTrain = std(Xtrain, 0, 1);

sigmaTrain(sigmaTrain == 0) = 1;

Xtrain = (Xtrain - muTrain) ./ sigmaTrain;
Xtest = (Xtest - muTrain) ./ sigmaTrain;

%% 5. SVM klasifikator

fprintf('\nTrenovanie SVM...\n');

tic;

svmTemplate = templateSVM( ...
    'KernelFunction', 'rbf', ...
    'BoxConstraint', 1, ...
    'KernelScale', 'auto');

modelSVM = fitcecoc( ...
    Xtrain, Ytrain, ...
    'Learners', svmTemplate, ...
    'Coding', 'onevsone');

timeTrainSVM = toc;

tic;
predSVM = predict(modelSVM, Xtest);
timeTestSVM = toc;

%% 6. MLP klasifikator

fprintf('Trenovanie MLP...\n');

classNames = categories(Y);
K = numel(classNames);

% Prevod kategorii na indexy 1,...,K
[~, trainClassID] = ismember( ...
    cellstr(Ytrain), classNames);

% One-hot kodovanie cielov
Ttrain = full(ind2vec(trainClassID'));

% MLP s jednou skrytou vrstvou
net = patternnet(32, 'trainscg');

net.layers{1}.transferFcn = 'poslin';
net.layers{2}.transferFcn = 'softmax';

net.performFcn = 'crossentropy';

% Vypnutie internej normalizacie vstupov
net.inputs{1}.processFcns = {};

% Trenovanie iba na trenovacich datach
net.divideFcn = 'dividetrain';

net.trainParam.epochs = 500;
net.trainParam.showWindow = false;

tic;
net = train(net, Xtrain', Ttrain);
timeTrainMLP = toc;

tic;
scoresMLP = net(Xtest');
timeTestMLP = toc;

[~, predID] = max(scoresMLP, [], 1);

predMLP = categorical( ...
    classNames(predID), classNames);

predMLP = predMLP(:);

%% 7. Vyhodnotenie klasifikacie

order = categorical(classNames, classNames);

[accSVM, metricsSVM, cmSVM] = ...
    evaluateModel(Ytest, predSVM, order);

[accMLP, metricsMLP, cmMLP] = ...
    evaluateModel(Ytest, predMLP, order);

fprintf('\n===== VYSLEDKY =====\n');
fprintf('SVM Accuracy: %.2f %%\n', accSVM*100);
fprintf('MLP Accuracy: %.2f %%\n', accMLP*100);

fprintf('\nSVM - metriky tried:\n');
disp(metricsSVM);

fprintf('\nMLP - metriky tried:\n');
disp(metricsMLP);

%% 8. Kontingencne matice

figure('Name','SVM - kontingencna matica');
confusionchart(Ytest, predSVM);
title('SVM - RBF');

figure('Name','MLP - kontingencna matica');
confusionchart(Ytest, predMLP);
title('MLP - 32 neuronov');

%% 9. Graficke porovnanie

figure('Name','Porovnanie SVM a MLP');

bar([accSVM, accMLP]*100);
set(gca, 'XTickLabel', {'SVM','MLP'});
ylabel('Uspesnost klasifikacie [%]');
title('Porovnanie SVM a MLP');
ylim([0 100]);
grid on;

%% 10. Tabulka vysledkov

results = table( ...
    ["SVM";"MLP"], ...
    [accSVM;accMLP]*100, ...
    [timeTrainSVM;timeTrainMLP], ...
    [timeTestSVM;timeTestMLP], ...
    'VariableNames', ...
    {'Model','Accuracy_percent', ...
     'TrainTime_s','TestTime_s'});

disp(results);

%% Pomocna funkcia: nacitanie datasetu

function [signals, labels] = loadRobotData(filename)

    fid = fopen(filename, 'r');

    if fid == -1
        error('Nepodarilo sa otvorit subor.');
    end

    signals = zeros(15,6,0);
    labels = strings(0,1);

    while ~feof(fid)

        line = strtrim(fgetl(fid));

        if isempty(line)
            continue;
        end

        % Riadok s nazvom triedy
        label = string(line);

        S = zeros(15,6);

        for j = 1:15
            dataLine = fgetl(fid);

            if ~ischar(dataLine)
                fclose(fid);
                error('Neuplna sekvencia v datasete.');
            end

            values = sscanf(dataLine, '%f')';

            if numel(values) ~= 6
                fclose(fid);
                error('Ocakavanych 6 hodnot v riadku.');
            end

            S(j,:) = values;
        end

        signals(:,:,end+1) = S;
        labels(end+1,1) = label;
    end

    fclose(fid);
end

%% Pomocna funkcia: metriky klasifikacie

function [accuracy, metrics, C] = ...
    evaluateModel(yTrue, yPred, order)

    C = confusionmat(yTrue, yPred, ...
        'Order', order);

    accuracy = sum(diag(C)) / sum(C(:));

    TP = diag(C);
    FP = sum(C,1)' - TP;
    FN = sum(C,2) - TP;

    precision = TP ./ max(TP+FP, 1);
    recall = TP ./ max(TP+FN, 1);

    F1 = 2*precision.*recall ./ ...
        max(precision+recall, eps);

    metrics = table( ...
        string(order(:)), ...
        precision, recall, F1, ...
        'VariableNames', ...
        {'Class','Precision','Recall','F1'});
end
