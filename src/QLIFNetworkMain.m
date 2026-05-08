
clear;
clc;
close all;


addpath(genpath(pwd));

fprintf('=======================================================\n');
fprintf('    QLIF Neural Network \n');
fprintf('=======================================================\n\n');

try

    fprintf('Step 1: Initializing configuration...\n');
    config = Config();

    fprintf('Step 2: Initializing data loader...\n');
    data_loader = MNISTDataLoader(config);

    fprintf('Step 3: Initializing network trainer...\n');
    trainer = Trainer(config, data_loader);
    

    fprintf('Step 4: Initializing network evaluator...\n');
    evaluator = Evaluator(config, trainer);
    

    fprintf('\n%s\n', repmat('=', 1, 50));
    fprintf('                  TRAINING PHASE\n');
    fprintf('%s\n', repmat('=', 1, 50));
    
    training_start_time = tic;
    trainer.train();
    training_time = toc(training_start_time);
    

    fprintf('\n%s\n', repmat('=', 1, 50));
    fprintf('                 EVALUATION PHASE\n');
    fprintf('%s\n', repmat('=', 1, 50));
    
    evaluation_start_time = tic;
    results = evaluator.evaluateNetwork({'train', 'test'});
    evaluation_time = toc(evaluation_start_time);

    fprintf('\n%s\n', repmat('=', 1, 50));
    fprintf('                VISUALIZATION PHASE\n');
    fprintf('%s\n', repmat('=', 1, 50));
    
    visualization_start_time = tic;
    evaluator.generateFullReport();
    visualization_time = toc(visualization_start_time);
    

    fprintf('\n%s\n', repmat('=', 1, 50));
    fprintf('                  FINAL SUMMARY\n');
    fprintf('%s\n', repmat('=', 1, 50));
    
    total_time = training_time + evaluation_time + visualization_time;
    
    fprintf('\n=== Performance Summary ===\n');
    fprintf('Training Time:     %s\n', Utils.formatTime(training_time));
    fprintf('Evaluation Time:   %s\n', Utils.formatTime(evaluation_time));
    fprintf('Visualization Time: %s\n', Utils.formatTime(visualization_time));
    fprintf('Total Time:        %s\n', Utils.formatTime(total_time));
    
    fprintf('\n=== Network Architecture ===\n');
    fprintf('Input Layer:   %d neurons (28x28 MNIST images)\n', config.NUM_INPUTS);
    fprintf('Hidden Layer:  %d QLIF neurons\n', config.NUM_HIDDEN);
    fprintf('Output Layer:  %d neurons (digit classes)\n', config.NUM_OUTPUTS);
    fprintf('Time Steps:    %d steps per inference\n', config.NUM_STEPS);
    
    fprintf('\n=== Training Configuration ===\n');
    fprintf('Epochs:        %d\n', config.NUM_EPOCHS);
    fprintf('Batch Size:    %d\n', config.BATCH_SIZE);
    fprintf('Learning Rate: %.3f\n', config.LEARNING_RATE);
    fprintf('Optimizer:     Adam (β₁=%.3f, β₂=%.3f)\n', config.BETA1, config.BETA2);
    
    if isfield(results, 'test')
        fprintf('\n=== Final Results ===\n');
        fprintf('Test Accuracy: %.2f%%\n', results.test.accuracy * 100);
        fprintf('Avg Precision: %.2f%%\n', mean(results.test.precision) * 100);
        fprintf('Avg Recall:    %.2f%%\n', mean(results.test.recall) * 100);
        fprintf('Avg F1-Score:  %.2f%%\n', mean(results.test.f1) * 100);
    end
    
    fprintf('\n=== Files Generated ===\n');
    if config.save_models
        fprintf('✓ Network models saved in: models/\n');
    end
    if config.save_plots
        fprintf('✓ Visualization plots saved in: plots/\n');
    end

    fprintf('\n%s\n', repmat('=', 1, 50));
    fprintf('      QLIF NETWORK TRAINING COMPLETED SUCCESSFULLY!\n');
    fprintf('%s\n\n', repmat('=', 1, 50));
    
catch ME
    % Error handling
    fprintf('\n%s\n', repmat('!', 1, 50));
    fprintf('                    ERROR OCCURRED\n');
    fprintf('%s\n', repmat('!', 1, 50));
    fprintf('Error in %s at line %d:\n', ME.stack(1).name, ME.stack(1).line);
    fprintf('%s\n', ME.message);
    fprintf('%s\n', repmat('!', 1, 50));
    
    % Print stack trace for debugging
    for i = 1:length(ME.stack)
        fprintf('  File: %s, Function: %s, Line: %d\n', ...
               ME.stack(i).file, ME.stack(i).name, ME.stack(i).line);
    end
    
    rethrow(ME);
end

fprintf('=== Demonstration Complete ===\n');
