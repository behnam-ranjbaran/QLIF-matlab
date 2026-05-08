

% --- User Parameters ---
axisName = 'Y';            % Mehvar rotation: 'X', 'Y', ya 'Z'
theta = 3.14;                % Meghdar rotation (radian)
nFrames = 60;              % Tedad frame-ha-ye animation
filename = sprintf('R%s_animation.gif', axisName); % Name file GIF-e khoruji

v_init = [1; 1; 1];         % Yani az noghte (1,1,1) shoro mishe
v_init = v_init / norm(v_init);  % Unit vector baraye vizual dorost

% --- Bloch Sphere (Vizual kardan) ---
[Xs, Ys, Zs] = sphere(100);

% --- Rotation Function be ezaye har axis ---
switch axisName
    case 'X'
        rotFunc = @(t)[1 0 0; 0 cos(t) -sin(t); 0 sin(t) cos(t)];
    case 'Y'
        rotFunc = @(t)[cos(t) 0 sin(t); 0 1 0; -sin(t) 0 cos(t)];
    case 'Z'
        rotFunc = @(t)[cos(t) -sin(t) 0; sin(t) cos(t) 0; 0 0 1];
end

traj = nan(3, nFrames); % Zakhire masir arrow

fig = figure('Color','w', 'Position', [200 200 600 600]);
hold on;
surf(Xs, Ys, Zs, 'FaceAlpha',0.2, 'EdgeColor','none');
shading interp; lighting gouraud; light('Position', [1 1 0.5], 'Style', 'infinite');

L = 1.2;
plot3([-L, L], [0, 0], [0, 0], 'k', 'LineWidth', 1);   % Mehvar X
plot3([0, 0], [-L, L], [0, 0], 'k', 'LineWidth', 1);   % Mehvar Y
plot3([0, 0], [0, 0], [-L, L], 'k', 'LineWidth', 1);   % Mehvar Z
text(L*1.05, 0, 0, 'X', 'FontSize', 12, 'FontWeight', 'bold');
text(0, L*1.05, 0, 'Y', 'FontSize', 12, 'FontWeight', 'bold');
text(0, 0, L*1.05, 'Z', 'FontSize', 12, 'FontWeight', 'bold');

axis equal off;
view(65, 15);

h_rot = quiver3(0, 0, 0, v_init(1), v_init(2), v_init(3), 'Color', 'r', 'LineWidth', 2, 'MaxHeadSize', 0.5);
h_traj = plot3(NaN, NaN, NaN, 'r-', 'LineWidth', 1.5);

% --- GIF Generation ---
angles = linspace(0, theta, nFrames);
for k = 1:nFrames
    t = angles(k);
    v = rotFunc(t) * v_init;
    traj(:, k) = v;
    set(h_rot, 'UData', v(1), 'VData', v(2), 'WData', v(3));
    set(h_traj, 'XData', traj(1,1:k), 'YData', traj(2,1:k), 'ZData', traj(3,1:k));
    title(sprintf('R%s Gate: θ = %.2f rad', axisName, t), 'FontSize', 14);
    drawnow;
    frame = getframe(fig);
    im = frame2im(frame);
    [imind, cm] = rgb2ind(im, 256);
    if k == 1
        imwrite(imind, cm, filename, 'gif', 'LoopCount', Inf, 'DelayTime', 0.05);
    else
        imwrite(imind, cm, filename, 'gif', 'WriteMode', 'append', 'DelayTime', 0.05);
    end
end
hold off;
fprintf('Animation saved to %s\n', filename);
