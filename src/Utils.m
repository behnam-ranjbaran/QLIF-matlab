classdef Utils < handle
    %UTILS Utility functions for QLIF Neural Network
    %   This class contains helper functions for weight initialization,
    %   optimization, and other utility operations.
    
    methods (Static)
        function W = kaimingUniformWeights(num_out, num_in)
            %KAIMINGUNIFORMWEIGHTS Kaiming (He) uniform weight initialization
            %   Weights are drawn from U(-bound, bound) where bound = sqrt(6 / fan_in)
            %   
            %   Inputs:
            %       num_out - Number of output neurons
            %       num_in  - Number of input neurons
            %   
            %   Outputs:
            %       W - Initialized weight matrix
            
            bound = sqrt(6 / single(num_in));
            W = (rand(num_out, num_in, 'single') * 2 - 1) * bound;
        end
        
        function [param, m, v] = adamUpdate(param, grad, m, v, lr, beta1, beta2, epsilon, t)
            %ADAMUPDATE Adam optimizer parameter update
            %   
            %   Inputs:
            %       param   - Parameter to update
            %       grad    - Gradient
            %       m       - First moment estimate
            %       v       - Second moment estimate
            %       lr      - Learning rate
            %       beta1   - First moment decay rate
            %       beta2   - Second moment decay rate
            %       epsilon - Small constant for numerical stability
            %       t       - Time step
            %   
            %   Outputs:
            %       param - Updated parameter
            %       m     - Updated first moment estimate
            %       v     - Updated second moment estimate
            
            % Update biased first moment estimate
            m = beta1 * m + (1 - beta1) * grad;
            
            % Update biased second moment estimate
            v = beta2 * v + (1 - beta2) * (grad .^ 2);
            
            % Compute bias-corrected first moment estimate
            m_hat = m / (1 - beta1^t);
            
            % Compute bias-corrected second moment estimate
            v_hat = v / (1 - beta2^t);
            
            % Update parameters
            param = param - lr * m_hat ./ (sqrt(v_hat) + epsilon);
        end
        
          function [loss, grad] = spikeLoss(mem, targets)
            %SPIKELOSS Compute spike-based loss for SNN without softmax
            %   
            %   Inputs:
            %       mem     - Memory potentials (num_classes x batch_size)
            %       targets - Target labels (1 x batch_size)
            %   
            %   Outputs:
            %       loss - Mean squared error loss
            %       grad - Gradient with respect to memory potentials
            
            [num_classes, batch_size] = size(mem);
            
            % Apply softmax with numerical stability
            max_mem = max(mem, [], 1);
            exp_mem = exp(bsxfun(@minus, mem, max_mem));
            s_denom = sum(exp_mem, 1);
            s = bsxfun(@rdivide, exp_mem, s_denom);
            
            % Compute loss
            loss = 0;
            for i = 1:batch_size
                target_idx = targets(i) + 1; % Convert to 1-indexed
                loss = loss - log(s(target_idx, i));
            end
            loss = loss / batch_size;
            
            % Compute gradient
            grad = s;
            for i = 1:batch_size
                target_idx = targets(i) + 1; % Convert to 1-indexed
                grad(target_idx, i) = grad(target_idx, i) - 1;
            end
            grad = grad / batch_size;
        end
        
        function accuracy = calculateAccuracy(predictions, targets)
            %CALCULATEACCURACY Calculate classification accuracy
            %   
            %   Inputs:
            %       predictions - Predicted labels
            %       targets     - True labels
            %   
            %   Outputs:
            %       accuracy - Classification accuracy (0-1)
            
            correct = sum(predictions == targets);
            accuracy = correct / length(targets);
        end
        
        function [precision, recall, f1, conf_matrix] = calculateMetrics(predictions, targets, num_classes)
            %CALCULATEMETRICS Calculate precision, recall, F1-score, and confusion matrix
            %   
            %   Inputs:
            %       predictions - Predicted labels
            %       targets     - True labels
            %       num_classes - Number of classes
            %   
            %   Outputs:
            %       precision   - Precision for each class
            %       recall      - Recall for each class
            %       f1          - F1-score for each class
            %       conf_matrix - Confusion matrix
            
            % Initialize outputs
            precision = zeros(num_classes, 1);
            recall = zeros(num_classes, 1);
            f1 = zeros(num_classes, 1);
            conf_matrix = zeros(num_classes, num_classes);
            
            % Build confusion matrix
            for i = 1:length(predictions)
                true_class = targets(i) + 1;    % Convert to 1-indexed
                pred_class = predictions(i) + 1; % Convert to 1-indexed
                conf_matrix(true_class, pred_class) = conf_matrix(true_class, pred_class) + 1;
            end
            
            % Calculate metrics for each class
            for class = 1:num_classes
                true_pos = conf_matrix(class, class);
                false_pos = sum(conf_matrix(:, class)) - true_pos;
                false_neg = sum(conf_matrix(class, :)) - true_pos;
                
                % Precision
                if (true_pos + false_pos) > 0
                    precision(class) = true_pos / (true_pos + false_pos);
                else
                    precision(class) = 0;
                end
                
                % Recall
                if (true_pos + false_neg) > 0
                    recall(class) = true_pos / (true_pos + false_neg);
                else
                    recall(class) = 0;
                end
                
                % F1-score
                if (precision(class) + recall(class)) > 0
                    f1(class) = 2 * precision(class) * recall(class) / ...
                               (precision(class) + recall(class));
                else
                    f1(class) = 0;
                end
            end
        end
        
        function timeStr = formatTime(seconds)
            %FORMATTIME Format time duration in HH:MM:SS format
            %   
            %   Inputs:
            %       seconds - Time duration in seconds
            %   
            %   Outputs:
            %       timeStr - Formatted time string
            
            hours = floor(seconds / 3600);
            minutes = floor((seconds - hours * 3600) / 60);
            secs = seconds - hours * 3600 - minutes * 60;
            
            timeStr = sprintf('%02d:%02d:%05.2f', hours, minutes, secs);
        end
        
        function printProgressBar(current, total, width)
            %PRINTPROGRESSBAR Print a simple progress bar
            %   
            %   Inputs:
            %       current - Current progress
            %       total   - Total amount
            %       width   - Width of progress bar (default: 50)
            
            if nargin < 3
                width = 50;
            end
            
            percent = current / total;
            filled = round(width * percent);
            
            bar = ['[' repmat('=', 1, filled) repmat(' ', 1, width - filled) ']'];
            fprintf('\r%s %.1f%% (%d/%d)', bar, percent * 100, current, total);
            
            if current == total
                fprintf('\n');
            end
        end
        
        function varargout = moveToDevice(use_gpu, varargin)
            %MOVETODEVICE Move variables to GPU or CPU based on configuration
            %   
            %   Inputs:
            %       use_gpu  - Boolean flag for GPU usage
            %       varargin - Variables to move
            %   
            %   Outputs:
            %       varargout - Variables moved to appropriate device
            
            varargout = cell(size(varargin));
            
            for i = 1:length(varargin)
                if use_gpu && ~isa(varargin{i}, 'gpuArray')
                    varargout{i} = gpuArray(varargin{i});
                elseif ~use_gpu && isa(varargin{i}, 'gpuArray')
                    varargout{i} = gather(varargin{i});
                else
                    varargout{i} = varargin{i};
                end
            end
        end
        
        function saveVariable(filename, varargin)
            %SAVEVARIABLE Save variables to .mat file with error handling
            %   
            %   Inputs:
            %       filename - Output filename
            %       varargin - Variables to save (name-value pairs)
            
            try
                % Create directory if it doesn't exist
                [filepath, ~, ~] = fileparts(filename);
                if ~isempty(filepath) && ~exist(filepath, 'dir')
                    mkdir(filepath);
                end
                
                % Save variables
                save(filename, varargin{:});
                fprintf('Variables saved to: %s\n', filename);
                
            catch e
                warning('Failed to save variables to %s: %s', filename, e.message);
            end
        end
        
        function validateInputs(inputs, expected_types, param_names)
            %VALIDATEINPUTS Validate function inputs
            %   
            %   Inputs:
            %       inputs         - Cell array of input values
            %       expected_types - Cell array of expected types
            %       param_names    - Cell array of parameter names
            
            if length(inputs) ~= length(expected_types)
                error('Number of inputs (%d) does not match expected (%d)', ...
                      length(inputs), length(expected_types));
            end
            
            for i = 1:length(inputs)
                if ~isa(inputs{i}, expected_types{i})
                    error('Parameter %s expected to be %s, got %s', ...
                          param_names{i}, expected_types{i}, class(inputs{i}));
                end
            end
        end
    end
end
