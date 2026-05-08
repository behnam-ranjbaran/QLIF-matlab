% Add path to src directory for QLIFNeuron class
addpath(fullfile(fileparts(pwd), 'src'));

% --- Parametr-haye Neuron va Simulation ---
threshold = 0.75;         % Threshold-e fire kardan-e neuron
T1 = 1;                   % Parametr-e timing (ba tavajoh be model)
N = 1;                    % Tedad state ha ya replication (agar lazem)
qlif_neuron = QLIFNeuron(threshold, T1, N); % Sakhte instance az class-e neuron

theta_param = pi/4;        % Meghdar-e theta baraye forward pass (faze spike)
tau_param = 10;            % Meghdar-e tau baraye decay (decay rate)
input_spike_strength = 1.0; % shedat spike-e voroodi

qlif_neuron.reset_mem(1); % Reset kardan-e membrane potential

% --- Parametr-haye Animation ---
fps = 30;                    % Frame per second baraye real-time animation
max_simulation_time = 60;    % Max zaman baraye simulation
epsilon = 1e-5;              % Threshold baraye check kardan-e near zero

% --- Event Scheduling ---
events = [
    struct('time', 3.5),     % Vaght-e etefagh oftadan-e spike
    struct('time', 4),
    struct('time', 4.5),
    struct('time', 7.5),
    struct('time', 8.5)
];

% --- Figure & Axes Layout ---
fig = figure('Position', [50, 50, 1400, 700], 'Name', 'Alpha Neuron Real-Time Simulation');

% Ax-e Bloch Sphere (vizual kardan-e quantum state ya potential)
ax_bloch = axes('Parent', fig, 'Position', [0.05, 0.075, 0.55, 0.85]); 
[X_s,Y_s,Z_s] = sphere(50);
surf(ax_bloch, X_s, Y_s, Z_s, 'FaceAlpha', 0.1, 'EdgeColor', 'none', 'FaceColor', [0.7 0.7 0.9]);
hold(ax_bloch, 'on');
plot3(ax_bloch, [-1.2 1.2], [0 0], [0 0], 'k-', 'LineWidth', 1);  % Mehvar X
plot3(ax_bloch, [0 0], [-1.2 1.2], [0 0], 'k-', 'LineWidth', 1);  % Mehvar Y
plot3(ax_bloch, [0 0], [0 0], [-1.2 1.2], 'k-', 'LineWidth', 1);  % Mehvar Z
text(ax_bloch, 0, 0, 1.3, '|0⟩', 'FontSize', 12);                % Label state 0
text(ax_bloch, 0, 0, -1.3, '|1⟩', 'FontSize', 12);               % Label state 1
h_arrow = quiver3(ax_bloch, 0,0,0, 0,0,1, 'LineWidth', 3, 'Color', 'r', 'MaxHeadSize', 0.4); % Arrow baraye neshun dadan state
axis(ax_bloch, 'equal'); grid(ax_bloch, 'on'); view(ax_bloch, 45, 20);
title(ax_bloch, 'Bloch Sphere State');
xlabel(ax_bloch,'X'); ylabel(ax_bloch,'Y'); zlabel(ax_bloch,'Z');
hold(ax_bloch, 'off');

% Plot-e spike-ha-ye voroodi (rast bala)
ax_input_spikes = axes('Parent', fig, 'Position', [0.65, 0.70, 0.32, 0.25]);
h_input_stems = stem(ax_input_spikes, NaN, NaN, 'g', 'MarkerFaceColor', 'g', 'LineWidth', 1.5);
xlabel(ax_input_spikes, 'Time (s)'); ylabel(ax_input_spikes, 'Input Spike');
title(ax_input_spikes, 'Input Spikes (Event Trigger)'); grid(ax_input_spikes, 'on');
ylim(ax_input_spikes, [0 1.2]); 

% Plot-e spike-ha-ye khoruji (rast miyaneh)
ax_output_spikes = axes('Parent', fig, 'Position', [0.65, 0.38, 0.32, 0.25]);
h_output_stems = stem(ax_output_spikes, NaN, NaN, 'm', 'MarkerFaceColor', 'm', 'LineWidth', 1.5);
xlabel(ax_output_spikes, 'Time (s)'); ylabel(ax_output_spikes, 'Output Spike');
title(ax_output_spikes, 'Output Spikes (Neuron Firing)'); grid(ax_output_spikes, 'on');
ylim(ax_output_spikes, [0 1.2]); 

% Plot-e membrane potential (rast paeen)
ax_mem = axes('Parent', fig, 'Position', [0.65, 0.06, 0.32, 0.25]);
h_mem_plot = plot(ax_mem, NaN, NaN, 'b-', 'LineWidth', 2);
hold(ax_mem, 'on');
h_threshold_line = plot(ax_mem, [0 1], [threshold threshold], 'r--'); % Khat threshold
xlabel(ax_mem, 'Time (s)'); ylabel(ax_mem, 'Membrane Potential');
title(ax_mem, 'Membrane Potential (Post-Reset)'); grid(ax_mem, 'on');
ylim(ax_mem, [-0.1, threshold + 0.2]);
h_mem_val_text = text(ax_mem, 0.05, threshold + 0.15, 'Mem: 0.000', 'FontSize', 10);
hold(ax_mem, 'off');

% Text feedback baraye action-ha
h_action_text = uicontrol('style','text',...
    'Position',[20 10 250 20],...
    'String','Action: Initializing...', 'FontSize',10, 'HorizontalAlignment', 'left');

% --- Buffer ha baraye record kardan data ---
time_points_history = [];              % Arshive zamani
mem_history_post_reset = [];           % Potansiel-e ghasha pas az reset
input_spike_log_times = [];            % Zamane spike-ha-ye voroodi
output_spike_log_times = [];           % Zamane spike-ha-ye khoruji

% --- Loop-e asli-ye animation ---
current_time = 0;
event_idx = 1;
simulation_running = true;

while simulation_running    set(h_action_text, 'String', 'Action: Decaying/Waiting'); 

    output_spike_generated_this_step = 0;
    mem_val_for_plots = qlif_neuron.mem;

    % Check kardan event haye schedule shode
    if event_idx <= length(events) && current_time >= events(event_idx).time
        input_spike_log_times = [input_spike_log_times, current_time];
        set(h_input_stems, 'XData', input_spike_log_times, 'YData', ones(size(input_spike_log_times)));
          % Ejraye forward (spike) ba theta va input
        [spk_out, ~] = qlif_neuron.forward(theta_param, tau_param, input_spike_strength);
        mem_val_for_plots = qlif_neuron.mem;
        output_spike_generated_this_step = spk_out;
        
        set(h_action_text, 'String', sprintf('Action: INPUT SPIKE %d (theta=%.1f)', length(input_spike_log_times), theta_param));
        event_idx = event_idx + 1;    else
        % Decay tabii (forward ba x=0 va theta=0)
        [spk_out_decay, ~] = qlif_neuron.forward(0, tau_param, 0);
        mem_val_for_plots = qlif_neuron.mem;
        output_spike_generated_this_step = spk_out_decay;
    end

    % --- Update plot-ha ---
    % 1. Bloch Sphere update (vizual state)
    phi_bloch = 2 * asin(sqrt(min(max(mem_val_for_plots, 0), 0.999)));
    arrow_x = sin(phi_bloch); 
    arrow_y = 0; 
    arrow_z = cos(phi_bloch);
    set(h_arrow, 'UData', arrow_x, 'VData', arrow_y, 'WData', arrow_z);
    title(ax_bloch, sprintf('Bloch Sphere (t=%.2fs)', current_time));

    % 2. Membrane potential (update plot)
    time_points_history = [time_points_history, current_time];
    mem_history_post_reset = [mem_history_post_reset, mem_val_for_plots];
    set(h_mem_plot, 'XData', time_points_history, 'YData', mem_history_post_reset);
    set(h_mem_val_text, 'String', sprintf('Mem: %.3f', mem_val_for_plots));
    
    % Update mehvar-x baraye time scroll
    current_xlim_end = max(current_time + 1, 5); 
    xlim(ax_mem, [0 current_xlim_end]);
    set(h_threshold_line, 'XData', [0 current_xlim_end]); 
    xlim(ax_input_spikes, [0 current_xlim_end]);
    xlim(ax_output_spikes, [0 current_xlim_end]);

    % 3. Output Spike-ha (vizual feedback & plot)
    if output_spike_generated_this_step == 1
        output_spike_log_times = [output_spike_log_times, current_time];
        set(h_output_stems, 'XData', output_spike_log_times, 'YData', ones(size(output_spike_log_times)));
        
        % Feedback rang baraye spike zadan va reset
        original_fig_color = get(fig, 'Color');
        set(fig, 'Color', [1 0.85 0.85]);
        set(h_action_text, 'String', 'Action: OUTPUT SPIKE & RESET!');
        
        if mem_val_for_plots < epsilon 
             set(h_arrow, 'UData', 0, 'VData', 0, 'WData', 1); % Reset arrow be |0>
        end

        drawnow; pause(0.15); 
        set(fig, 'Color', original_fig_color);
    end
    
    drawnow limitrate; 
    
    current_time = current_time + (1/fps);    % Check condition-ha baraye payan simulation
    all_events_processed = (event_idx > length(events));
    neuron_is_at_zero = (qlif_neuron.mem < epsilon);

    if current_time >= max_simulation_time || (all_events_processed && neuron_is_at_zero)
        simulation_running = false;
        if current_time >= max_simulation_time
            set(h_action_text, 'String', 'Action: Max sim time reached.');
            disp('Max simulation time reached.');
        elseif all_events_processed && neuron_is_at_zero
             set(h_action_text, 'String', 'Action: Neuron at |0⟩ & events done.');
             disp('Neuron at |0⟩ and all events processed.');
        end
    end
    
    if simulation_running 
        pause(1/fps * 0.8); % Control speed baraye fluidity behtarin
    end
end

set(h_action_text, 'String', 'Action: Simulation Finished.');
title(ax_bloch, sprintf('Bloch Sphere (t=%.2fs - Finished)', current_time - (1/fps))); 
disp('Animation finished.');
