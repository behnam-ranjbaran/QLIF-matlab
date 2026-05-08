classdef MNISTDataLoader < handle
    %QLIFNETWORKDATA Data loading and preprocessing utilities for QLIF Network
    %   This class handles MNIST data loading, preprocessing, and batch generation
    
    properties (Access = private)
        config                  % Configuration object
        train_images           % Training images
        train_labels           % Training labels
        test_images            % Test images
        test_labels            % Test labels
        data_loaded = false    % Flag to check if data is loaded
    end
    
    methods
        function obj = MNISTDataLoader(config)
            %QLIFNETWORKDATA Constructor
            %   Initialize data loader with configuration
            
            if nargin < 1 || isempty(config)
                error('Configuration object is required');
            end
            obj.config = config;
        end
        
        function loadData(obj)
            %LOADDATA Load and preprocess MNIST dataset
            
            if obj.config.verbose
                fprintf('Loading MNIST dataset...\n');
            end
            
            % Check and extract compressed files
            obj.extractCompressedFiles();
            
            % Load training and test data
            try
                [obj.train_images, obj.train_labels] = obj.readMNIST('train');
                [obj.test_images, obj.test_labels] = obj.readMNIST('test');
                
                if obj.config.verbose
                    fprintf('Successfully loaded MNIST dataset!\n');
                    fprintf('Training set: %d images\n', size(obj.train_images, 3));
                    fprintf('Test set: %d images\n', size(obj.test_images, 3));
                end
                
            catch e
                error('Failed to load MNIST dataset: %s', e.message);
            end
            
            % Preprocess data
            obj.preprocessData();
            
            obj.data_loaded = true;
        end
        
        function [train_images, train_labels, test_images, test_labels] = getData(obj)
            %GETDATA Get loaded and preprocessed data
            
            if ~obj.data_loaded
                obj.loadData();
            end
            
            train_images = obj.train_images;
            train_labels = obj.train_labels;
            test_images = obj.test_images;
            test_labels = obj.test_labels;
        end
        
        function [batch_x, batch_targets] = getBatch(obj, dataset, batch_idx, batch_size)
            %GETBATCH Get a specific batch from the dataset
            %   dataset: 'train' or 'test'
            %   batch_idx: batch indices
            %   batch_size: size of the batch
            
            if ~obj.data_loaded
                obj.loadData();
            end
            
            if strcmp(dataset, 'train')
                images = obj.train_images;
                labels = obj.train_labels;
            else
                images = obj.test_images;
                labels = obj.test_labels;
            end
            
            % Extract batch
            batch_images = images(:, :, batch_idx);
            batch_labels = labels(batch_idx);
            
            % Reshape for network input
            batch_x = reshape(batch_images, obj.config.NUM_INPUTS, length(batch_idx));
            batch_targets = reshape(batch_labels, 1, length(batch_idx));
        end
        
        function [shuffled_images, shuffled_labels] = shuffleTrainingData(obj)
            %SHUFFLETRAININGDATA Shuffle training data for each epoch
            
            if ~obj.data_loaded
                obj.loadData();
            end
            
            perm = randperm(size(obj.train_images, 3));
            shuffled_images = obj.train_images(:, :, perm);
            shuffled_labels = obj.train_labels(perm);
        end
          function num_batches = getNumBatches(obj, dataset, batch_size)
            %GETNUMBATCHES Get number of batches for a dataset
            
            if ~obj.data_loaded
                obj.loadData();
            end
            
            if strcmp(dataset, 'train')
                total_samples = size(obj.train_images, 3);
            else
                total_samples = size(obj.test_images, 3);
            end
            
            num_batches = floor(total_samples / batch_size);
        end
          function loaded = isDataLoaded(obj)
            %ISDATALOADED Check if data has been loaded
            loaded = obj.data_loaded;
        end
        
        function size_info = getDatasetSize(obj, dataset)
            %GETDATASETSIZE Get the size of specified dataset
            %   dataset: 'train' or 'test'
            %   Returns: number of samples in the dataset
            
            if ~obj.data_loaded
                obj.loadData();
            end
            
            if strcmp(dataset, 'train')
                size_info = size(obj.train_images, 3);
            else
                size_info = size(obj.test_images, 3);
            end
        end
    end
    
    methods (Access = private)        function extractCompressedFiles(obj)
            %EXTRACTCOMPRESSEDFILES Extract MNIST compressed files if needed
            
            % Use absolute path to avoid current directory issues
            script_dir = fileparts(mfilename('fullpath'));
            data_path = fullfile(script_dir, obj.config.DATA_PATH);
            
            % Define file paths
            files_to_extract = {
                'train-images-idx3-ubyte.gz', 'train-images-idx3-ubyte';
                'train-labels-idx1-ubyte.gz', 'train-labels-idx1-ubyte';
                't10k-images-idx3-ubyte.gz', 't10k-images-idx3-ubyte';
                't10k-labels-idx1-ubyte.gz', 't10k-labels-idx1-ubyte'
            };
            
            for i = 1:size(files_to_extract, 1)
                gz_file = fullfile(data_path, files_to_extract{i, 1});
                extracted_file = fullfile(data_path, files_to_extract{i, 2});
                
                if ~exist(extracted_file, 'file') && exist(gz_file, 'file')
                    if obj.config.verbose
                        fprintf('Extracting %s\n', gz_file);
                    end
                    gunzip(gz_file);
                end
                
                if ~exist(extracted_file, 'file')
                    error('Could not find or extract file: %s', extracted_file);
                end
            end
        end
          function [images, labels] = readMNIST(obj, dataset)
            %READMNIST Read MNIST dataset files
            
            % Use absolute path to avoid current directory issues
            script_dir = fileparts(mfilename('fullpath'));
            data_path = fullfile(script_dir, obj.config.DATA_PATH);
            
            if strcmp(dataset, 'train')
                images_file = fullfile(data_path, 'train-images-idx3-ubyte');
                labels_file = fullfile(data_path, 'train-labels-idx1-ubyte');
            else
                images_file = fullfile(data_path, 't10k-images-idx3-ubyte');
                labels_file = fullfile(data_path, 't10k-labels-idx1-ubyte');
            end
            
            % Read images
            if obj.config.verbose
                fprintf('Reading images from %s\n', images_file);
            end
            
            fid = fopen(images_file, 'rb');
            if fid < 0
                error('Could not open images file: %s', images_file);
            end
            
            % Read header
            magic = fread(fid, 1, 'int32', 0, 'ieee-be');
            if magic ~= 2051
                fclose(fid);
                error('Invalid magic number in images file: %d (expected 2051)', magic);
            end
            
            num_images = fread(fid, 1, 'int32', 0, 'ieee-be');
            num_rows = fread(fid, 1, 'int32', 0, 'ieee-be');
            num_cols = fread(fid, 1, 'int32', 0, 'ieee-be');
            
            if obj.config.verbose
                fprintf('Found %d images of size %dx%d\n', num_images, num_rows, num_cols);
            end
            
            % Read image data
            images = fread(fid, [num_rows * num_cols, num_images], 'unsigned char');
            images = reshape(images, num_rows, num_cols, num_images);
            fclose(fid);
            
            % Read labels
            if obj.config.verbose
                fprintf('Reading labels from %s\n', labels_file);
            end
            
            fid = fopen(labels_file, 'rb');
            if fid < 0
                error('Could not open labels file: %s', labels_file);
            end
            
            magic = fread(fid, 1, 'int32', 0, 'ieee-be');
            if magic ~= 2049
                fclose(fid);
                error('Invalid magic number in labels file: %d (expected 2049)', magic);
            end
            
            num_labels = fread(fid, 1, 'int32', 0, 'ieee-be');
            if obj.config.verbose
                fprintf('Found %d labels\n', num_labels);
            end
            
            labels = fread(fid, num_labels, 'unsigned char');
            fclose(fid);
            
            % Verify dimensions
            if num_images ~= num_labels
                warning('Number of images (%d) does not match number of labels (%d)', ...
                       num_images, num_labels);
            end
        end
        
        function preprocessData(obj)
            %PREPROCESSDATA Normalize and prepare data for training
            
            if obj.config.verbose
                fprintf('Preprocessing data...\n');
            end
            
            % Normalize images to [0, 1]
            obj.train_images = single(obj.train_images) / 255;
            obj.test_images = single(obj.test_images) / 255;
            
            % Convert to GPU arrays if using GPU
            if obj.config.use_gpu
                obj.train_images = gpuArray(obj.train_images);
                obj.train_labels = gpuArray(obj.train_labels);
                obj.test_images = gpuArray(obj.test_images);
                obj.test_labels = gpuArray(obj.test_labels);
                
                if obj.config.verbose
                    fprintf('Data moved to GPU\n');
                end
            end
        end
    end
end
