classdef Trainer < handle
    %QLIFNETWORKTRAINER Training class for QLIF Neural Network
    %   This class handles the training loop, forward/backward passes,
    %   and network parameter updates.
    
    properties (Access = private)
        config              % Configuration object
        data_loader         % Data loader object
        
        % Network layers
        fcq1, fct1, lif1    % First layer parameters and LIF neuron
        fcq2, fct2, lif2    % Second layer parameters and LIF neuron
        
        % Adam optimizer state
        adam_state          % Structure containing all Adam optimizer states
        t                   % Time step for Adam optimizer
        
        % Training history
        training_history    % Structure to store training metrics
    end
    
    methods
        function obj = Trainer(config, data_loader)
            %TRAINER Constructor
            %   Initialize trainer with configuration and data loader
            
            obj.config = config;
            obj.data_loader = data_loader;
            obj.t = 0;
            
            % Initialize network
            obj.initializeNetwork();
            obj.initializeAdamOptimizer();
            obj.initializeTrainingHistory();
        end
        
        function train(obj)
            %TRAIN Main training loop
            
            if obj.config.verbose
                fprintf('Starting training...\n');
                obj.config.displayConfig();
            end
            
            start_time = tic;
            
            % Load data
            obj.data_loader.loadData();
            
            % Training loop
            for epoch = 1:obj.config.NUM_EPOCHS
                epoch_start_time = tic;
                
                if obj.config.verbose
                    fprintf('\n--- Epoch %d/%d ---\n', epoch, obj.config.NUM_EPOCHS);
                end
                
                obj.trainEpoch(epoch);
                
                epoch_time = toc(epoch_start_time);
                obj.training_history.epoch_times(epoch) = epoch_time;
                
                if obj.config.verbose
                    fprintf('Epoch %d completed in %s\n', epoch, ...
                           Utils.formatTime(epoch_time));
                end
                
                % Save model if enabled
                if obj.config.save_models
                    obj.saveModel(epoch);
                end
            end
            
            total_time = toc(start_time);
            
            if obj.config.verbose
                fprintf('\nTraining completed in %s\n', ...
                       Utils.formatTime(total_time));
            end
            
            obj.training_history.total_time = total_time;
        end
        
        function [accuracy, predictions] = evaluate(obj, dataset)
            %EVALUATE Evaluate network on specified dataset
            %   
            %   Inputs:
            %       dataset - 'train' or 'test'
            %   
            %   Outputs:
            %       accuracy    - Classification accuracy
            %       predictions - Array of predicted labels
            
            if obj.config.verbose
                fprintf('Evaluating on %s set...\n', dataset);
            end
            
            num_batches = obj.data_loader.getNumBatches(dataset, obj.config.BATCH_SIZE);
            
            all_predictions = [];
            all_targets = [];
            total_loss = 0;            processed_batches = 0;
            for batch = 1:num_batches
                % Get batch data
                batch_start = (batch-1)*obj.config.BATCH_SIZE + 1;
                batch_end = min(batch*obj.config.BATCH_SIZE, ...
                               obj.data_loader.getDatasetSize(dataset));
                batch_idx = batch_start:batch_end;
                
                if length(batch_idx) < obj.config.BATCH_SIZE
                    continue; % Skip incomplete batches
                end
                
                [batch_x, batch_targets] = obj.data_loader.getBatch(dataset, batch_idx, obj.config.BATCH_SIZE);
                
                % Forward pass
                [spk2_rec, mem2_rec, ~] = obj.forwardPass(batch_x);
                
                % Calculate predictions
                spk_sum = zeros(size(spk2_rec{1}));
                for step = 1:obj.config.NUM_STEPS
                    spk_sum = spk_sum + spk2_rec{step};
                end
                
                [~, batch_predictions] = max(spk_sum, [], 1);
                batch_predictions = batch_predictions - 1; % Convert to 0-based
                  % Calculate loss
                batch_loss = 0;
                for step = 1:obj.config.NUM_STEPS
                    [step_loss, ~] = Utils.spikeLoss(mem2_rec{step}, batch_targets);
                    batch_loss = batch_loss + step_loss;
                end
                
                total_loss = total_loss + batch_loss;
                processed_batches = processed_batches + 1;
                
                % Store predictions and targets
                all_predictions = [all_predictions, batch_predictions];
                all_targets = [all_targets, batch_targets];
                
                % Progress update
                if obj.config.verbose && mod(batch, 20) == 0
                    Utils.printProgressBar(batch, num_batches);
                end
            end
            
            % Calculate final metrics
            accuracy = Utils.calculateAccuracy(all_predictions, all_targets);
            avg_loss = total_loss / processed_batches;
            
            if obj.config.verbose
                fprintf('\n%s Set Results:\n', upper(dataset));
                fprintf('  Accuracy: %.2f%% (%d/%d correct)\n', ...
                       accuracy*100, sum(all_predictions == all_targets), length(all_targets));
                fprintf('  Average Loss: %.4f\n', avg_loss);
            end
            
            predictions = all_predictions;
        end
        
        function history = getTrainingHistory(obj)
            %GETTRAININGHISTORY Get training history
            history = obj.training_history;
        end
        
        function network = getNetwork(obj)
            %GETNETWORK Get current network parameters
            network = struct();
            network.fcq1 = obj.fcq1;
            network.fct1 = obj.fct1;
            network.lif1 = obj.lif1;
            network.fcq2 = obj.fcq2;
            network.fct2 = obj.fct2;            network.lif2 = obj.lif2;
        end
        
        function data_loader = getDataLoader(obj)
            %GETDATALOADER Get the data loader instance
            data_loader = obj.data_loader;
        end
        
        function loadModel(obj, model_data)
            %LOADMODEL Load model parameters from saved data
            %   This method is used for inference with a pre-trained model
            
            % Load network parameters
            obj.fcq1 = model_data.network.fcq1;
            obj.fct1 = model_data.network.fct1;
            obj.fcq2 = model_data.network.fcq2;
            obj.fct2 = model_data.network.fct2;
            
            % Load neurons (they contain the trained state)
            obj.lif1 = model_data.network.lif1;
            obj.lif2 = model_data.network.lif2;
        end
    end
    
    methods (Access = private)
        function initializeNetwork(obj)
            %INITIALIZENETWORK Initialize network layers and parameters
            
            if obj.config.verbose
                fprintf('Initializing network layers...\n');
            end
            
            % Add path for QLIFNeuron
            addpath(pwd);
            
            try
                % Layer 1 parameters
                obj.fcq1 = struct();
                obj.fcq1.W = Utils.kaimingUniformWeights(obj.config.NUM_HIDDEN, obj.config.NUM_INPUTS);
                obj.fcq1.b = zeros(obj.config.NUM_HIDDEN, 1, 'single');
                
                obj.fct1 = struct();
                obj.fct1.W = Utils.kaimingUniformWeights(obj.config.NUM_HIDDEN, obj.config.NUM_INPUTS);
                obj.fct1.b = zeros(obj.config.NUM_HIDDEN, 1, 'single');
                
                obj.lif1 = QLIFNeuron(obj.config.ALPHA, obj.config.BETA, obj.config.NUM_HIDDEN);
                
                % Layer 2 parameters
                obj.fcq2 = struct();
                obj.fcq2.W = Utils.kaimingUniformWeights(obj.config.NUM_OUTPUTS, obj.config.NUM_HIDDEN);
                obj.fcq2.b = zeros(obj.config.NUM_OUTPUTS, 1, 'single');
                
                obj.fct2 = struct();
                obj.fct2.W = Utils.kaimingUniformWeights(obj.config.NUM_OUTPUTS, obj.config.NUM_HIDDEN);
                obj.fct2.b = zeros(obj.config.NUM_OUTPUTS, 1, 'single');
                
                obj.lif2 = QLIFNeuron(obj.config.ALPHA, obj.config.BETA, obj.config.NUM_OUTPUTS);
                
                if obj.config.verbose
                    fprintf('Network layers initialized successfully\n');
                end
                
            catch e
                error('Failed to initialize network: %s\nMake sure QLIFNeuron.m is in the path', e.message);
            end
            
            % Move to GPU if enabled
            if obj.config.use_gpu
                obj.moveNetworkToGPU();
            end
        end
        
        function moveNetworkToGPU(obj)
            %MOVENETWORKTOGPU Move network parameters to GPU
            
            [obj.fcq1.W, obj.fcq1.b, obj.fct1.W, obj.fct1.b, ...
             obj.fcq2.W, obj.fcq2.b, obj.fct2.W, obj.fct2.b] = ...
             Utils.moveToDevice(true, ...
                obj.fcq1.W, obj.fcq1.b, obj.fct1.W, obj.fct1.b, ...
                obj.fcq2.W, obj.fcq2.b, obj.fct2.W, obj.fct2.b);
            
            if obj.config.verbose
                fprintf('Network parameters moved to GPU\n');
            end
        end
        
        function initializeAdamOptimizer(obj)
            %INITIALIZEADAMOPTIMIZER Initialize Adam optimizer state variables
            
            obj.adam_state = struct();
            
            % Initialize moment estimates for all parameters
            obj.adam_state.m_fcq1_W = zeros(size(obj.fcq1.W), 'like', obj.fcq1.W);
            obj.adam_state.v_fcq1_W = zeros(size(obj.fcq1.W), 'like', obj.fcq1.W);
            obj.adam_state.m_fcq1_b = zeros(size(obj.fcq1.b), 'like', obj.fcq1.b);
            obj.adam_state.v_fcq1_b = zeros(size(obj.fcq1.b), 'like', obj.fcq1.b);
            
            obj.adam_state.m_fct1_W = zeros(size(obj.fct1.W), 'like', obj.fct1.W);
            obj.adam_state.v_fct1_W = zeros(size(obj.fct1.W), 'like', obj.fct1.W);
            obj.adam_state.m_fct1_b = zeros(size(obj.fct1.b), 'like', obj.fct1.b);
            obj.adam_state.v_fct1_b = zeros(size(obj.fct1.b), 'like', obj.fct1.b);
            
            obj.adam_state.m_fcq2_W = zeros(size(obj.fcq2.W), 'like', obj.fcq2.W);
            obj.adam_state.v_fcq2_W = zeros(size(obj.fcq2.W), 'like', obj.fcq2.W);
            obj.adam_state.m_fcq2_b = zeros(size(obj.fcq2.b), 'like', obj.fcq2.b);
            obj.adam_state.v_fcq2_b = zeros(size(obj.fcq2.b), 'like', obj.fcq2.b);
            
            obj.adam_state.m_fct2_W = zeros(size(obj.fct2.W), 'like', obj.fct2.W);
            obj.adam_state.v_fct2_W = zeros(size(obj.fct2.W), 'like', obj.fct2.W);
            obj.adam_state.m_fct2_b = zeros(size(obj.fct2.b), 'like', obj.fct2.b);
            obj.adam_state.v_fct2_b = zeros(size(obj.fct2.b), 'like', obj.fct2.b);
            
            if obj.config.verbose
                fprintf('Adam optimizer initialized\n');
            end
        end
        
        function initializeTrainingHistory(obj)
            %INITIALIZETRAININGHISTORY Initialize training history tracking
            
            obj.training_history = struct();
            obj.training_history.train_loss = [];
            obj.training_history.test_loss = [];
            obj.training_history.train_accuracy = [];
            obj.training_history.test_accuracy = [];
            obj.training_history.epoch_times = zeros(obj.config.NUM_EPOCHS, 1);
            obj.training_history.iterations = [];
            obj.training_history.total_time = 0;
        end
        
        function trainEpoch(obj, epoch)
            %TRAINEPOCH Train for one epoch
            
            % Shuffle training data
            [train_images_shuffled, train_labels_shuffled] = obj.data_loader.shuffleTrainingData();
            
            num_batches = obj.data_loader.getNumBatches('train', obj.config.BATCH_SIZE);
            
            for batch = 1:num_batches
                % Get batch data
                batch_idx = (batch-1)*obj.config.BATCH_SIZE + 1 : batch*obj.config.BATCH_SIZE;
                [batch_x, batch_targets] = obj.data_loader.getBatch('train', batch_idx, obj.config.BATCH_SIZE);
                
                % Forward pass
                [spk2_rec, mem2_rec, states] = obj.forwardPass(batch_x);
                
                % Calculate loss
                train_loss = obj.calculateTotalLoss(mem2_rec, batch_targets);
                
                % Backward pass and parameter update
                obj.backwardPass(batch_x, batch_targets, spk2_rec, mem2_rec, states);
                
                % Record metrics and print progress
                if mod(batch, obj.config.REPORT_EVERY) == 0
                    obj.recordAndPrintProgress(epoch, batch, batch_x, batch_targets, train_loss);
                end
            end
        end
        
        function [spk2_rec, mem2_rec, states] = forwardPass(obj, x)
            %FORWARDPASS Perform forward pass through the network
            
            B = size(x, 2);
            
            % Initialize membrane potentials
            mem1 = obj.lif1.reset_mem(B, x);
            mem2 = obj.lif2.reset_mem(B, x);
            
            % Initialize recording arrays
            spk2_rec = cell(obj.config.NUM_STEPS, 1);
            mem2_rec = cell(obj.config.NUM_STEPS, 1);
            
            % Initialize state storage for backpropagation
            states = struct();
            states.theta1 = cell(obj.config.NUM_STEPS, 1);
            states.tau1 = cell(obj.config.NUM_STEPS, 1);
            states.spk_in1 = cell(obj.config.NUM_STEPS, 1);
            states.spk1 = cell(obj.config.NUM_STEPS, 1);
            states.mem1 = cell(obj.config.NUM_STEPS, 1);
            states.theta2 = cell(obj.config.NUM_STEPS, 1);
            states.tau2 = cell(obj.config.NUM_STEPS, 1);
            states.spk_in2 = cell(obj.config.NUM_STEPS, 1);
            
            % Time step loop
            for step = 1:obj.config.NUM_STEPS
                % Layer 1
                theta1 = abs(obj.fcq1.W * x + obj.fcq1.b) * pi;
                tau1 = abs(obj.fct1.W * x + obj.fct1.b) * 200;
                spk_in1 = single(obj.fcq1.W * x + obj.fcq1.b > 0);
                [spk1, mem1] = obj.lif1.forward(theta1, tau1, spk_in1);
                
                % Layer 2
                theta2 = abs(obj.fcq2.W * spk1 + obj.fcq2.b) * pi;
                tau2 = abs(obj.fct2.W * spk1 + obj.fct2.b) * 200;
                spk_in2 = single(obj.fcq2.W * spk1 + obj.fcq2.b > 0);
                [spk2, mem2] = obj.lif2.forward(theta2, tau2, spk_in2);
                
                % Store outputs
                spk2_rec{step} = spk2;
                mem2_rec{step} = mem2;
                
                % Store states
                states.theta1{step} = theta1;
                states.tau1{step} = tau1;
                states.spk_in1{step} = spk_in1;
                states.spk1{step} = spk1;
                states.mem1{step} = mem1;
                states.theta2{step} = theta2;
                states.tau2{step} = tau2;
                states.spk_in2{step} = spk_in2;
            end
        end
        
        function total_loss = calculateTotalLoss(obj, mem2_rec, targets)
            %CALCULATETOTALLOSS Calculate total loss across all time steps
              total_loss = 0;
            for step = 1:obj.config.NUM_STEPS
                [step_loss, ~] = Utils.spikeLoss(mem2_rec{step}, targets);
                total_loss = total_loss + step_loss;
            end
        end        function backwardPass(obj, x, targets, spk2_rec, mem2_rec, states)
            %BACKWARDPASS Perform backward pass and update parameters
            
            % Initialize gradients
            grad_fcq1_W = zeros(size(obj.fcq1.W), 'like', obj.fcq1.W);
            grad_fcq1_b = zeros(size(obj.fcq1.b), 'like', obj.fcq1.b);
            grad_fct1_W = zeros(size(obj.fct1.W), 'like', obj.fct1.W);
            grad_fct1_b = zeros(size(obj.fct1.b), 'like', obj.fct1.b);
            grad_fcq2_W = zeros(size(obj.fcq2.W), 'like', obj.fcq2.W);
            grad_fcq2_b = zeros(size(obj.fcq2.b), 'like', obj.fcq2.b);
            grad_fct2_W = zeros(size(obj.fct2.W), 'like', obj.fct2.W);
            grad_fct2_b = zeros(size(obj.fct2.b), 'like', obj.fct2.b);            % Backward pass through time - CORRECTED GRADIENT COMPUTATION
            for step = 1:obj.config.NUM_STEPS
                % Get loss gradient - DO NOT normalize by time steps here
                [~, dloss_dmem2] = Utils.spikeLoss(mem2_rec{step}, targets);
                
                % Backward through layer 2
                [grad_theta2, grad_tau2, grad_spk1] = obj.lif2.backward(...
                    states.theta2{step}, states.tau2{step}, states.spk_in2{step}, ...
                    mem2_rec{step}, dloss_dmem2);
                
                % Accumulate gradients for layer 2 parameters - NO DIVISION BY NUM_STEPS
                spk1_curr = states.spk1{step};
                
                % Gradient for fcq2 weights and biases
                grad_fcq2_W = grad_fcq2_W + grad_theta2 * spk1_curr';
                grad_fcq2_b = grad_fcq2_b + sum(grad_theta2, 2);
                
                % Gradient for fct2 weights and biases  
                grad_fct2_W = grad_fct2_W + grad_tau2 * spk1_curr';
                grad_fct2_b = grad_fct2_b + sum(grad_tau2, 2);
                
                % Gradient flowing back to spk1
                grad_spk1_total = obj.fcq2.W' * grad_theta2 + obj.fct2.W' * grad_tau2;

                % Backward through layer 1
                [grad_theta1, grad_tau1, ~] = obj.lif1.backward(...
                    states.theta1{step}, states.tau1{step}, states.spk_in1{step}, ...
                    states.mem1{step}, grad_spk1_total);
                
                % Accumulate gradients for layer 1 parameters - NO DIVISION BY NUM_STEPS
                
                % Gradient for fcq1 weights and biases
                grad_fcq1_W = grad_fcq1_W + grad_theta1 * x';
                grad_fcq1_b = grad_fcq1_b + sum(grad_theta1, 2);
                
                % Gradient for fct1 weights and biases
                grad_fct1_W = grad_fct1_W + grad_tau1 * x';
                grad_fct1_b = grad_fct1_b + sum(grad_tau1, 2);
            end
            
            % Apply gradient clipping to prevent explosion
            grad_norm = sqrt(norm(grad_fcq1_W, 'fro')^2 + norm(grad_fcq1_b)^2 + ...
                           norm(grad_fct1_W, 'fro')^2 + norm(grad_fct1_b)^2 + ...
                           norm(grad_fcq2_W, 'fro')^2 + norm(grad_fcq2_b)^2 + ...
                           norm(grad_fct2_W, 'fro')^2 + norm(grad_fct2_b)^2);
            
            max_grad_norm = 5.0; % Increased gradient clipping threshold
            if grad_norm > max_grad_norm
                scale = max_grad_norm / grad_norm;
                grad_fcq1_W = grad_fcq1_W * scale;
                grad_fcq1_b = grad_fcq1_b * scale;
                grad_fct1_W = grad_fct1_W * scale;
                grad_fct1_b = grad_fct1_b * scale;
                grad_fcq2_W = grad_fcq2_W * scale;
                grad_fcq2_b = grad_fcq2_b * scale;
                grad_fct2_W = grad_fct2_W * scale;
                grad_fct2_b = grad_fct2_b * scale;
            end            
            % Update parameters using Adam optimizer
            obj.updateParameters(grad_fcq1_W, grad_fcq1_b, grad_fct1_W, grad_fct1_b, ...
                               grad_fcq2_W, grad_fcq2_b, grad_fct2_W, grad_fct2_b);
        end
        
        function updateParameters(obj, grad_fcq1_W, grad_fcq1_b, grad_fct1_W, grad_fct1_b, ...
                                      grad_fcq2_W, grad_fcq2_b, grad_fct2_W, grad_fct2_b)
            %UPDATEPARAMETERS Update network parameters using Adam optimizer
            
            obj.t = obj.t + 1;
            
            % Update layer 1 parameters
            [obj.fcq1.W, obj.adam_state.m_fcq1_W, obj.adam_state.v_fcq1_W] = ...
                Utils.adamUpdate(obj.fcq1.W, grad_fcq1_W, ...
                obj.adam_state.m_fcq1_W, obj.adam_state.v_fcq1_W, ...
                obj.config.LEARNING_RATE, obj.config.BETA1, obj.config.BETA2, obj.config.EPSILON, obj.t);
            
            [obj.fcq1.b, obj.adam_state.m_fcq1_b, obj.adam_state.v_fcq1_b] = ...
                Utils.adamUpdate(obj.fcq1.b, grad_fcq1_b, ...
                obj.adam_state.m_fcq1_b, obj.adam_state.v_fcq1_b, ...
                obj.config.LEARNING_RATE, obj.config.BETA1, obj.config.BETA2, obj.config.EPSILON, obj.t);
            
            [obj.fct1.W, obj.adam_state.m_fct1_W, obj.adam_state.v_fct1_W] = ...
                Utils.adamUpdate(obj.fct1.W, grad_fct1_W, ...
                obj.adam_state.m_fct1_W, obj.adam_state.v_fct1_W, ...
                obj.config.LEARNING_RATE, obj.config.BETA1, obj.config.BETA2, obj.config.EPSILON, obj.t);
            
            [obj.fct1.b, obj.adam_state.m_fct1_b, obj.adam_state.v_fct1_b] = ...
                Utils.adamUpdate(obj.fct1.b, grad_fct1_b, ...
                obj.adam_state.m_fct1_b, obj.adam_state.v_fct1_b, ...
                obj.config.LEARNING_RATE, obj.config.BETA1, obj.config.BETA2, obj.config.EPSILON, obj.t);
            
            % Update layer 2 parameters
            [obj.fcq2.W, obj.adam_state.m_fcq2_W, obj.adam_state.v_fcq2_W] = ...
                Utils.adamUpdate(obj.fcq2.W, grad_fcq2_W, ...
                obj.adam_state.m_fcq2_W, obj.adam_state.v_fcq2_W, ...
                obj.config.LEARNING_RATE, obj.config.BETA1, obj.config.BETA2, obj.config.EPSILON, obj.t);
            
            [obj.fcq2.b, obj.adam_state.m_fcq2_b, obj.adam_state.v_fcq2_b] = ...
                Utils.adamUpdate(obj.fcq2.b, grad_fcq2_b, ...
                obj.adam_state.m_fcq2_b, obj.adam_state.v_fcq2_b, ...
                obj.config.LEARNING_RATE, obj.config.BETA1, obj.config.BETA2, obj.config.EPSILON, obj.t);
            
            [obj.fct2.W, obj.adam_state.m_fct2_W, obj.adam_state.v_fct2_W] = ...
                Utils.adamUpdate(obj.fct2.W, grad_fct2_W, ...
                obj.adam_state.m_fct2_W, obj.adam_state.v_fct2_W, ...
                obj.config.LEARNING_RATE, obj.config.BETA1, obj.config.BETA2, obj.config.EPSILON, obj.t);
            
            [obj.fct2.b, obj.adam_state.m_fct2_b, obj.adam_state.v_fct2_b] = ...
                Utils.adamUpdate(obj.fct2.b, grad_fct2_b, ...
                obj.adam_state.m_fct2_b, obj.adam_state.v_fct2_b, ...
                obj.config.LEARNING_RATE, obj.config.BETA1, obj.config.BETA2, obj.config.EPSILON, obj.t);
        end
        
        function recordAndPrintProgress(obj, epoch, batch, batch_x, batch_targets, train_loss)
            %RECORDANDPRINTPROGRESS Record metrics and print training progress
            
            % Calculate training accuracy
            [~, ~, ~] = obj.forwardPass(batch_x);
            train_acc = obj.calculateBatchAccuracy(batch_x, batch_targets);
              % Get test batch for evaluation
            test_batch_size = min(obj.config.BATCH_SIZE, 1000); % Smaller test batch for speed            % Get total number of test samples
            if isa(obj.data_loader, 'MNISTDataLoader')
                % For MNISTDataLoader, get test images size
                total_test_samples = obj.data_loader.getDatasetSize('test');
            else
                % Fallback: assume 10,000 test samples for MNIST
                total_test_samples = 10000;
            end
            
            % Get random starting index for test batch
            max_start_idx = max(1, total_test_samples - test_batch_size + 1);
            test_start_idx = randi([1, max_start_idx]);
            test_idx = test_start_idx:min(test_start_idx + test_batch_size - 1, total_test_samples);
            
            [test_batch_x, test_batch_targets] = obj.data_loader.getBatch('test', ...
                test_idx, length(test_idx));
            
            % Calculate test metrics
            [test_spk2_rec, test_mem2_rec, ~] = obj.forwardPass(test_batch_x);
            test_loss = obj.calculateTotalLoss(test_mem2_rec, test_batch_targets);
            test_acc = obj.calculateBatchAccuracy(test_batch_x, test_batch_targets);
            
            % Record history
            obj.training_history.train_loss = [obj.training_history.train_loss, train_loss];
            obj.training_history.test_loss = [obj.training_history.test_loss, test_loss];
            obj.training_history.train_accuracy = [obj.training_history.train_accuracy, train_acc];
            obj.training_history.test_accuracy = [obj.training_history.test_accuracy, test_acc];
            obj.training_history.iterations = [obj.training_history.iterations, ...
                (epoch-1)*obj.data_loader.getNumBatches('train', obj.config.BATCH_SIZE) + batch];
            
            % Print progress
            if obj.config.verbose
                fprintf('Epoch %d, Batch %d: Train Loss=%.4f, Test Loss=%.4f, Train Acc=%.2f%%, Test Acc=%.2f%%\n', ...
                       epoch, batch, train_loss, test_loss, train_acc*100, test_acc*100);
            end
        end
        
        function accuracy = calculateBatchAccuracy(obj, data, targets)
            %CALCULATEBATCHACCURACY Calculate accuracy for a batch
            
            [spk_rec, ~, ~] = obj.forwardPass(data);
            
            % Sum spikes over time
            spk_sum = zeros(size(spk_rec{1}));
            for step = 1:obj.config.NUM_STEPS
                spk_sum = spk_sum + spk_rec{step};
            end
            
            % Get predictions
            [~, predictions] = max(spk_sum, [], 1);
            predictions = predictions - 1; % Convert to 0-based
            
            % Calculate accuracy
            accuracy = Utils.calculateAccuracy(predictions, targets);
        end
          function saveModel(obj, epoch)
            %SAVEMODEL Save current model state
            
            filename = fullfile(obj.config.MODELS_PATH, sprintf('model_epoch_%d.mat', epoch));
            
            % Prepare model data
            model_data = struct();
            model_data.config = obj.config;
            model_data.network = obj.getNetwork();
            model_data.adam_state = obj.adam_state;
            model_data.t = obj.t;            model_data.epoch = epoch;
            model_data.training_history = obj.training_history;
            try
                save(filename, 'model_data');
                if obj.config.verbose
                    fprintf('Model saved to: %s\n', filename);
                end
            catch e
                warning('QSNN:SaveError', 'Failed to save model: %s', e.message);
            end
        end
    end
end
