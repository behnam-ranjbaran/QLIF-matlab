classdef Config <  handle
    %QLIFNETWORKCONFIG Configuration class for QLIF Neural Network
    %   This class contains all configuration parameters for the QLIF network
    %   including architecture, training, and optimization parameters.
    
    properties (Constant)
        % Network Architecture
        NUM_INPUTS = 28*28;         % Input layer size (MNIST: 28x28)
        NUM_HIDDEN = 1000;          % Hidden layer size
        NUM_OUTPUTS = 10;           % Output layer size (10 classes for MNIST)
        NUM_STEPS = 25;             % Number of time steps for spiking simulation
        
        % Training Parameters
        BATCH_SIZE = 200;           % Training batch size
        NUM_EPOCHS = 1;             % Number of training epochs
          % Adam Optimizer Parameters
        LEARNING_RATE = 1e-4;       % Learning rate (reduced from 5e-3)
        BETA1 = 0.9;                % Adam beta1 parameter
        BETA2 = 0.999;              % Adam beta2 parameter
        EPSILON = 1e-8;             % Adam epsilon parameter
        
        % QLIFNeuron Parameters
        ALPHA = 0.75;               % Membrane potential decay factor
        BETA = 60;                  % Reset voltage
        
        % Data Parameters
        TRAIN_SIZE = 60000;         % MNIST training set size
        TEST_SIZE = 10000;          % MNIST test set size
        IMAGE_HEIGHT = 28;          % MNIST image height
        IMAGE_WIDTH = 28;           % MNIST image width
        
        % File Paths
        DATA_PATH = 'dataset/mnist';   % Relative path to MNIST data
        MODELS_PATH = 'models';     % Path to save models
        PLOTS_PATH = 'plots';       % Path to save plots
        
        % Reporting
        REPORT_EVERY = 50;          % Print progress every N batches
    end
    
    properties (Access = public)
        % Runtime configuration
        use_gpu = false;            % Whether to use GPU acceleration
        verbose = true;             % Whether to print detailed output
        save_models = true;         % Whether to save models after each epoch
        save_plots = true;          % Whether to save plots
    end
    
    methods        function obj = Config()
            %CONFIG Constructor
            %   Initialize configuration and check GPU availability
            
            % Check GPU availability
            if gpuDeviceCount > 0
                obj.use_gpu = true;
                if obj.verbose
                    fprintf('GPU detected and will be used for computation\n');
                end
            else
                obj.use_gpu = false;
                if obj.verbose
                    fprintf('No GPU detected, using CPU computation\n');
                end
            end
            
            % Create necessary directories
            obj.createDirectories();
        end
        
        function createDirectories(obj)
            %CREATEDIRECTORIES Create necessary directories for saving outputs
            
            if obj.save_models && ~exist(obj.MODELS_PATH, 'dir')
                mkdir(obj.MODELS_PATH);
                if obj.verbose
                    fprintf('Created models directory: %s\n', obj.MODELS_PATH);
                end
            end
            
            if obj.save_plots && ~exist(obj.PLOTS_PATH, 'dir')
                mkdir(obj.PLOTS_PATH);
                if obj.verbose
                    fprintf('Created plots directory: %s\n', obj.PLOTS_PATH);
                end
            end
        end
        
        function displayConfig(obj)
            %DISPLAYCONFIG Display current configuration
            
            fprintf('\n=== QLIF Network Configuration ===\n');
            fprintf('Network Architecture:\n');
            fprintf('  Input Layer:  %d neurons\n', obj.NUM_INPUTS);
            fprintf('  Hidden Layer: %d neurons\n', obj.NUM_HIDDEN);
            fprintf('  Output Layer: %d neurons\n', obj.NUM_OUTPUTS);
            fprintf('  Time Steps:   %d\n', obj.NUM_STEPS);
            
            fprintf('\nTraining Parameters:\n');
            fprintf('  Batch Size:   %d\n', obj.BATCH_SIZE);
            fprintf('  Epochs:       %d\n', obj.NUM_EPOCHS);
            fprintf('  Learning Rate: %.6f\n', obj.LEARNING_RATE);
            
            fprintf('\nHardware:\n');
            fprintf('  GPU Enabled:  %s\n', obj.getBooleanString(obj.use_gpu));
            
            fprintf('\nOutput Settings:\n');
            fprintf('  Save Models:  %s\n', obj.getBooleanString(obj.save_models));
            fprintf('  Save Plots:   %s\n', obj.getBooleanString(obj.save_plots));
            fprintf('  Verbose:      %s\n', obj.getBooleanString(obj.verbose));
            fprintf('=====================================\n\n');
        end
        
        function str = getBooleanString(~, value)
            %GETBOOLEANSTRING Convert boolean to readable string
            if value
                str = 'Yes';
            else
                str = 'No';
            end
        end
    end
end
