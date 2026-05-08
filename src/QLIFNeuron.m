classdef QLIFNeuron < handle
    % QLIFNeuron - Quantum Leaky Integrate-and-Fire Neuron
    % Professional implementation matching Python AlphaSurrogate class
    %
    % Forward: [spk, mem] = forward(theta, tau, x)
    % Backward: [dtheta, dtau, dx] = backward(theta, tau, x, mem, grad_out)

    properties
        mem         % (N×B) membrane potential
        threshold   % scalar threshold value
        T1          % scalar time constant
        N           % number of neurons
    end    methods
        function obj = QLIFNeuron(threshold, T1, N)

            if nargin < 1, threshold = 0.75; end
            if nargin < 2, T1 = 60; end
            if nargin < 3, N = 1; end

            obj.threshold = single(threshold);
            obj.T1 = single(T1);
            obj.N = N;
            obj.mem = single(0);
        end

        function mem = reset_mem(obj, B, like)
            % Reset membrane potential
            if nargin < 2 || isempty(B), B = 1; end
            if nargin < 3, like = []; end

            obj.mem = zeros(obj.N, B, 'single');
            if ~isempty(like) && isa(like, 'gpuArray')
                obj.mem = gpuArray(obj.mem);
            end
            mem = obj.mem;
        end

        function [spk_out, mem_new] = forward(obj, theta, tau, x)

            theta = single(theta);
            tau = single(tau);
            x = single(x);


            if isa(x, 'gpuArray')
                theta = gpuArray(theta);
                tau = gpuArray(tau);
            end

            B = size(x, 2);
            if size(obj.mem, 2) ~= B
                obj.mem = zeros(obj.N, B, 'like', x);
            end


            mem_exp = max(obj.mem .* exp(-tau ./ obj.T1), 1e-8);
            mem_clamped = max(obj.mem, 1e-8);
            
            gamma = -2 .* asin(sqrt(mem_exp));

            phi = zeros(size(obj.mem), 'like', x);
            idx = obj.mem < obj.threshold;
            phi(idx) = 2 .* asin(sqrt(mem_clamped(idx)));

            Theta = sin((theta + phi) .* x ./ 2).^2;
            Gamma = sin((gamma + phi) .* (1 - x) ./ 2).^2;

            mem_new = zeros(size(obj.mem), 'like', x);
            mem_new(idx) = Gamma(idx) + Theta(idx);

            mem_new(~idx) = 0;

            % Spike generation
            spk_out = single(mem_new > obj.threshold);

            mem_new(mem_new > 1) = 0;

            obj.mem = mem_new;
        end

        
        function [dtheta, dtau, dx] = backward(obj, theta, tau, x, mem, grad_out)
         
            theta = single(theta);
            tau = single(tau);
            x = single(x);
            mem = single(mem);
            grad_out = single(grad_out);
            
            if isa(mem, 'gpuArray')
                grad_out = gpuArray(grad_out);
            end


            grad_mem = grad_out ./ (1 + (pi .* mem).^2);

            mem_clamped = max(mem, 1e-8);
            mem_exp = max(mem .* exp(-tau ./ obj.T1), 1e-8);
            sqrt_mem = sqrt(mem_clamped);
            sqrt_mem_exp = sqrt(mem_exp);
            

            dtheta = (x .* sin(x .* (theta + 2 .* asin(sqrt_mem)))) ./ 2;

            denom = 2 .* obj.T1 .* sqrt(max(1 - mem_exp, 1e-8));
            dtau = ((x - 1) .* sqrt_mem_exp .* ...
                   sin(2 .* (x - 1) .* (asin(sqrt_mem) - asin(sqrt_mem_exp)))) ./ denom;
            

            dtheta = dtheta .* grad_mem;
            dtau = dtau .* grad_mem;
            dx = grad_mem; 
        end
    end
end
