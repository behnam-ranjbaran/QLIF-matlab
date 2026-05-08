classdef Evaluator < handle
    %QLIFNETWORKEVALUATOR Evaluation and visualization class for QLIF Network
    %   This class handles network evaluation, metrics calculation,
    %   and results visualization.
    
    properties (Access = private)
        config          % Configuration object
        trainer         % Trainer object
        results         % Evaluation results
    end
    
    methods
        function obj = Evaluator(config, trainer)
            %QLIFNETWORKEVALUATOR Constructor
            %   Initialize evaluator with configuration and trainer
            
            obj.config = config;
            obj.trainer = trainer;
            obj.results = struct();
        end
        
        function results = evaluateNetwork(obj, datasets)
            %EVALUATENETWORK Comprehensive evaluation of the network
            %   
            %   Inputs:
            %       datasets - Cell array of datasets to evaluate ('train', 'test')
            %   
            %   Outputs:
            %       results - Structure containing evaluation results
            
            if nargin < 2
                datasets = {'train', 'test'};
            end
            
            if obj.config.verbose
                fprintf('\n=== Network Evaluation ===\n');
            end
            
            obj.results = struct();
            
            for i = 1:length(datasets)
                dataset = datasets{i};
                
                if obj.config.verbose
                    fprintf('\nEvaluating on %s set...\n', dataset);
                end
                
                % Evaluate dataset
                [accuracy, predictions] = obj.trainer.evaluate(dataset);
                  % Get true labels for the evaluated samples
                data_loader = obj.trainer.getDataLoader();
                [~, ~, ~, test_labels] = data_loader.getData();
                if strcmp(dataset, 'train')
                    [~, train_labels, ~, ~] = data_loader.getData();
                    true_labels = train_labels;
                else
                    true_labels = test_labels;
                end
                
                % Calculate detailed metrics
                [precision, recall, f1, conf_matrix] = Utils.calculateMetrics(...
                    predictions, true_labels(1:length(predictions)), obj.config.NUM_OUTPUTS);
                
                % Calculate weighted averages
                class_counts = sum(conf_matrix, 2);
                weighted_precision = sum(precision .* class_counts) / sum(class_counts);
                weighted_recall = sum(recall .* class_counts) / sum(class_counts);
                weighted_f1 = sum(f1 .* class_counts) / sum(class_counts);
                
                % Store results
                obj.results.(dataset) = struct();
                obj.results.(dataset).accuracy = accuracy;
                obj.results.(dataset).predictions = predictions;
                obj.results.(dataset).true_labels = true_labels(1:length(predictions));
                obj.results.(dataset).precision = precision;
                obj.results.(dataset).recall = recall;
                obj.results.(dataset).f1 = f1;
                obj.results.(dataset).weighted_precision = weighted_precision;
                obj.results.(dataset).weighted_recall = weighted_recall;
                obj.results.(dataset).weighted_f1 = weighted_f1;
                obj.results.(dataset).confusion_matrix = conf_matrix;
                
                % Print detailed results
                obj.printDetailedResults(dataset);
            end
            
            if obj.config.verbose
                fprintf('\n=== Evaluation Complete ===\n');
            end
            
            results = obj.results;
        end
        
        function plotTrainingHistory(obj)
            %PLOTTRAININGHISTORY Plot training loss and accuracy curves
            
            history = obj.trainer.getTrainingHistory();
            
            if isempty(history.iterations)
                warning('No training history available to plot');
                return;
            end
            
            % Create figure with subplots
            figure('Position', [100, 100, 1200, 500]);
            
            % Plot loss curves
            subplot(1, 2, 1);
            plot(history.iterations, history.train_loss, 'b-', 'LineWidth', 2, 'DisplayName', 'Train Loss');
            hold on;
            plot(history.iterations, history.test_loss, 'r-', 'LineWidth', 2, 'DisplayName', 'Test Loss');
            xlabel('Iteration');
            ylabel('Loss');
            title('Training and Test Loss');
            legend('Location', 'best');
            grid on;
            
            % Plot accuracy curves
            subplot(1, 2, 2);
            plot(history.iterations, history.train_accuracy * 100, 'b-', 'LineWidth', 2, 'DisplayName', 'Train Accuracy');
            hold on;
            plot(history.iterations, history.test_accuracy * 100, 'r-', 'LineWidth', 2, 'DisplayName', 'Test Accuracy');
            xlabel('Iteration');
            ylabel('Accuracy (%)');
            title('Training and Test Accuracy');
            legend('Location', 'best');
            grid on;
              % Save plot if enabled
            if obj.config.save_plots
                % Get the src directory path and construct absolute path
                src_dir = fileparts(mfilename('fullpath'));
                plots_dir = fullfile(src_dir, obj.config.PLOTS_PATH);
                filename = fullfile(plots_dir, 'training_history.png');
                try
                    saveas(gcf, filename);
                    if obj.config.verbose
                        fprintf('Training history plot saved to: %s\n', filename);
                    end
                catch e
                    warning('Failed to save training history plot: %s', e.message);
                end
            end
        end
        
        function plotConfusionMatrix(obj, dataset)
            %PLOTCONFUSIONMATRIX Plot confusion matrix for specified dataset
            %   
            %   Inputs:
            %       dataset - 'train' or 'test'
            
            if nargin < 2
                dataset = 'test';
            end
            
            if ~isfield(obj.results, dataset)
                warning('No results available for dataset: %s', dataset);
                return;
            end
            
            conf_matrix = obj.results.(dataset).confusion_matrix;
            
            % Create figure
            figure('Position', [100, 100, 800, 600]);            % Plot confusion matrix
            imagesc(conf_matrix);
            colormap('parula');
            colorbar;
            
            % Add labels and title
            title(sprintf('Confusion Matrix - %s Set', upper(dataset)), 'FontSize', 14);
            xlabel('Predicted Label', 'FontSize', 12);
            ylabel('True Label', 'FontSize', 12);
            
            % Set axis properties
            set(gca, 'XTick', 1:obj.config.NUM_OUTPUTS, 'XTickLabel', 0:obj.config.NUM_OUTPUTS-1);
            set(gca, 'YTick', 1:obj.config.NUM_OUTPUTS, 'YTickLabel', 0:obj.config.NUM_OUTPUTS-1);
            axis square;
              % Add text annotations with adaptive color
            max_val = max(conf_matrix(:));
            for i = 1:size(conf_matrix, 1)
                for j = 1:size(conf_matrix, 2)
                    % Use black text for light backgrounds, white for dark
                    if conf_matrix(i, j) > max_val/2
                        text_color = 'white';
                    else
                        text_color = 'black';
                    end
                    
                    text(j, i, num2str(conf_matrix(i, j)), ...
                         'HorizontalAlignment', 'center', ...
                         'VerticalAlignment', 'middle', ...
                         'Color', text_color, ...
                         'FontSize', 12, ...
                         'FontWeight', 'bold');
                end
            end
              % Save plot if enabled
            if obj.config.save_plots
                % Get the src directory path and construct absolute path
                src_dir = fileparts(mfilename('fullpath'));
                plots_dir = fullfile(src_dir, obj.config.PLOTS_PATH);
                filename = fullfile(plots_dir, sprintf('confusion_matrix_%s.png', dataset));
                try
                    saveas(gcf, filename);
                    if obj.config.verbose
                        fprintf('Confusion matrix plot saved to: %s\n', filename);
                    end
                catch e
                    warning('Failed to save confusion matrix plot: %s', e.message);
                end
            end
        end
        
        function plotClassMetrics(obj, dataset)
            %PLOTCLASSMETRICS Plot per-class precision, recall, and F1-score
            %   
            %   Inputs:
            %       dataset - 'train' or 'test'
            
            if nargin < 2
                dataset = 'test';
            end
            
            if ~isfield(obj.results, dataset)
                warning('No results available for dataset: %s', dataset);
                return;
            end
            
            precision = obj.results.(dataset).precision;
            recall = obj.results.(dataset).recall;
            f1 = obj.results.(dataset).f1;
            
            % Create figure
            figure('Position', [100, 100, 1000, 600]);
            
            classes = 0:obj.config.NUM_OUTPUTS-1;
            x = 1:length(classes);
            width = 0.25;
            
            % Create bar plot
            bar(x - width, precision, width, 'DisplayName', 'Precision', 'FaceColor', [0.3, 0.7, 0.9]);
            hold on;
            bar(x, recall, width, 'DisplayName', 'Recall', 'FaceColor', [0.9, 0.7, 0.3]);
            bar(x + width, f1, width, 'DisplayName', 'F1-Score', 'FaceColor', [0.7, 0.9, 0.3]);
            
            % Add labels and formatting
            xlabel('Class', 'FontSize', 12);
            ylabel('Score', 'FontSize', 12);
            title(sprintf('Per-Class Metrics - %s Set', upper(dataset)), 'FontSize', 14);
            legend('Location', 'best');
            
            set(gca, 'XTick', x, 'XTickLabel', classes);
            ylim([0, 1.1]);
            grid on;
            
            % Add value labels on bars
            for i = 1:length(classes)
                text(i - width, precision(i) + 0.02, sprintf('%.3f', precision(i)), ...
                     'HorizontalAlignment', 'center', 'FontSize', 8);
                text(i, recall(i) + 0.02, sprintf('%.3f', recall(i)), ...
                     'HorizontalAlignment', 'center', 'FontSize', 8);
                text(i + width, f1(i) + 0.02, sprintf('%.3f', f1(i)), ...
                     'HorizontalAlignment', 'center', 'FontSize', 8);
            end
            
            % Save plot if enabled
            if obj.config.save_plots
                filename = fullfile(obj.config.PLOTS_PATH, sprintf('class_metrics_%s.png', dataset));
                try
                    saveas(gcf, filename);
                    if obj.config.verbose
                        fprintf('Class metrics plot saved to: %s\n', filename);
                    end
                catch e
                    warning('Failed to save class metrics plot: %s', e.message);
                end
            end
        end
        
        function plotTimingAnalysis(obj)
            %PLOTTIMINGANALYSIS Plot training time analysis
            
            history = obj.trainer.getTrainingHistory();
            
            if isempty(history.epoch_times) || all(history.epoch_times == 0)
                warning('No timing data available to plot');
                return;
            end
            
            % Create figure
            figure('Position', [100, 100, 800, 600]);
            
            epochs = 1:length(history.epoch_times);
            
            % Plot epoch times
            bar(epochs, history.epoch_times, 'FaceColor', [0.2, 0.6, 0.8]);
            
            % Add formatting
            xlabel('Epoch', 'FontSize', 12);
            ylabel('Time (seconds)', 'FontSize', 12);
            title('Training Time per Epoch', 'FontSize', 14);
            grid on;
            
            % Add value labels on bars
            for i = 1:length(epochs)
                text(i, history.epoch_times(i) + max(history.epoch_times)*0.01, ...
                     sprintf('%.1fs', history.epoch_times(i)), ...
                     'HorizontalAlignment', 'center', 'FontSize', 10);
            end
            
            % Add total time annotation
            total_time = sum(history.epoch_times);
            text(0.7 * length(epochs), 0.9 * max(history.epoch_times), ...
                 sprintf('Total Time: %s', Utils.formatTime(total_time)), ...
                 'FontSize', 12, 'FontWeight', 'bold', ...
                 'BackgroundColor', 'white', 'EdgeColor', 'black');
            
            % Save plot if enabled
            if obj.config.save_plots
                filename = fullfile(obj.config.PLOTS_PATH, 'timing_analysis.png');
                try
                    saveas(gcf, filename);
                    if obj.config.verbose
                        fprintf('Timing analysis plot saved to: %s\n', filename);
                    end
                catch e
                    warning('Failed to save timing analysis plot: %s', e.message);
                end
            end
        end
        
        function generateFullReport(obj)
            %GENERATEFULLREPORT Generate comprehensive evaluation report
            
            if obj.config.verbose
                fprintf('\n=== Generating Full Evaluation Report ===\n');
            end
            
            % Evaluate network if not already done
            if isempty(fieldnames(obj.results))
                obj.evaluateNetwork();
            end
            
            % Generate all plots
            try
                obj.plotTrainingHistory();
                obj.plotConfusionMatrix('test');
                obj.plotClassMetrics('test');
                obj.plotTimingAnalysis();
                
                if obj.config.verbose
                    fprintf('All evaluation plots generated\n');
                end
                
            catch e
                warning('Error generating plots: %s', e.message);
            end
            
            % Save detailed results
            obj.saveDetailedResults();
              if obj.config.verbose
                fprintf('=== Report Generation Complete ===\n');
            end
        end
        
        function results = getResults(obj)
            %GETRESULTS Get evaluation results
            results = obj.results;
        end
    end
    
    methods (Access = private)
        function printDetailedResults(obj, dataset)
            %PRINTDETAILEDRESULTS Print detailed evaluation results
            
            result = obj.results.(dataset);
            
            fprintf('\n--- %s Set Results ---\n', upper(dataset));
            fprintf('Overall Accuracy: %.4f (%.2f%%)\n', result.accuracy, result.accuracy * 100);
            fprintf('Weighted Precision: %.4f\n', result.weighted_precision);
            fprintf('Weighted Recall: %.4f\n', result.weighted_recall);
            fprintf('Weighted F1-Score: %.4f\n', result.weighted_f1);
            
            fprintf('\nPer-Class Metrics:\n');
            fprintf('Class\tPrecision\tRecall\t\tF1-Score\n');
            fprintf('-----\t---------\t------\t\t--------\n');
            for i = 1:obj.config.NUM_OUTPUTS
                fprintf('%d\t%.4f\t\t%.4f\t\t%.4f\n', i-1, ...
                       result.precision(i), result.recall(i), result.f1(i));
            end
        end
          function saveDetailedResults(obj)
            %SAVEDETAILEDRESULTS Save detailed results to file
            
            % Get the src directory path and construct absolute path
            src_dir = fileparts(mfilename('fullpath'));
            plots_dir = fullfile(src_dir, obj.config.PLOTS_PATH);
            filename = fullfile(plots_dir, 'evaluation_results.mat');
            
            try
                % Prepare comprehensive results
                evaluation_data = struct();
                evaluation_data.config = obj.config;
                evaluation_data.results = obj.results;
                evaluation_data.training_history = obj.trainer.getTrainingHistory();
                evaluation_data.timestamp = datetime('now');
                
                save(filename, 'evaluation_data');
                
                if obj.config.verbose
                    fprintf('Detailed results saved to: %s\n', filename);
                end
                
            catch e
                warning('Failed to save detailed results: %s', e.message);
            end
        end
    end
end
