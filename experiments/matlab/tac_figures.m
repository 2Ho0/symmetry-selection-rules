function tac_figures(which)
%TAC_FIGURES  Result figures of the paper: "rules", "design" and "hardware" (Figs. 3, 4 and 5).
%   tac_figures                     draws all three; tac_figures('design') draws one.
%   Arrays: results/matlab/fig3_charge_classification.mat (E1), tac_cycles.mat (E41) with tac_noise.mat (E42) and
%   tac_order.mat (E44), tac_hardware.mat (E39) with tac_hardware_first.mat (E39b). No simulation or fit runs here.
%   Output: results/matlab/tac_<name>.pdf (vector, used by the paper) and .png (preview).
%   Print widths of IEEEtran: column 252 pt, text 516 pt, included at scale 1. Every text is 9 pt and black. Labels that
%   contain mathematics are set completely with the LaTeX interpreter, the others in Times New Roman.
if nargin < 1, which = ["rules", "design", "hardware"]; end
S = style(fullfile(fileparts(mfilename('fullpath')), '..', '..', 'results', 'matlab'));
for w = string(which)
    switch w
        case "rules", rules(S);
        case "design", design(S);
        case "hardware", hardware(S);
    end
end
end

% ------------------------------------------------------------------------------------------------------------
function rules(S)
% error of a charge-0 observable against time for imperfections of charge 0, 1 and 2
d = load(fullfile(S.dir, 'fig3_charge_classification.mat'));
W = 516; H = 141; w = 131; h = 74; x0 = [38, 208.5, 379]; y0 = 31;
fig = newfig(W, H);
charge = {'0', '\pm1', '\pm2'};
hh = gobjects(1, numel(d.gammas) + 1);
for c = 1:3
    r = 1;
    ax = panel(fig, S, [x0(c), y0, w, h], ['(', char('a' + c - 1), ')']);
    set(ax, 'YScale', 'log');
    for g = 1:numel(d.gammas)
        hh(g) = plot(ax, d.T, squeeze(d.delta(r, c, g, :)), '-', 'Color', S.ORD(g, :), 'LineWidth', 1.0);
    end
    hh(end) = plot(ax, d.T, squeeze(d.bound(r, c, :)), '--', 'Color', S.ORANGE, 'LineWidth', 1.1);
    v = [reshape(d.delta(r, c, :, :), 1, []), reshape(d.bound(r, c, :), 1, [])];
    e = [floor(log10(min(v(v > 0)))), ceil(log10(max(v)))];
    ylim(ax, 10 .^ e); xlim(ax, [0 20]); ax.XTick = 0:5:20;
    if diff(e) > 5, decades(ax, 'y', fliplr(e(2) - 1:-2:e(1))); else, decades(ax, 'y', e(1):e(2)); end
    text(ax, w / 2, h + 9, ['$\delta H$ of charge $', charge{c}, '$'], 'Units', 'points', S.L{:}, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'baseline');
    xlabel(ax, 'time $t$ ($1/J_0$)', S.L{:});
    if c == 1, ylabel(ax, 'error $|\Delta(t)|$', S.L{:}); end
end
names = [arrayfun(@(g) sprintf('$\\gamma_c=%g$', g), d.gammas(:)', 'UniformOutput', false), {'bound for $\gamma_c=2$'}];
topleg(ax, S, hh, names, [W / 2, H - 8], 5, 'latex');
save_fig(fig, S, 'tac_rules');
end

% ------------------------------------------------------------------------------------------------------------
function design(S)
% (a) error against the number of steps, (b) smallest error against the native error without and with random Pauli errors,
% (c) turning native error, also for the time-symmetric order 0, pi, pi, 0 of the phases within a cycle
d = load(fullfile(S.dir, 'tac_cycles.mat'));
p = load(fullfile(S.dir, 'tac_noise.mat'));
o = load(fullfile(S.dir, 'tac_order.mat'));
assert(max(abs(p.kappa - d.kappa)) < 1e-12 && abs(p.rate - 1e-4) < 1e-12);
assert(max(abs(o.theta(:) - d.theta(:))) < 1e-9 && o.n == 32 && o.kappa == 0.01);
W = 516; H = 172; y0 = 31; h = 108; w = 130; x0 = [40, 212, 384];
fig = newfig(W, H);
law = {S.none, S.unif, S.cycle};
k0 = 4;                                                            % kappa = 0.0095

ax = panel(fig, S, [x0(1) y0 w h], '(a)');
set(ax, 'XScale', 'log', 'YScale', 'log');
hs = plot(ax, d.n, d.trotter, ':', 'Color', S.GREY, 'LineWidth', 1.1);
hl = gobjects(1, 3);
for l = 1:3
    plot(ax, d.n, squeeze(d.D_A(l, k0, :)), law{l}.line, 'Color', law{l}.col, 'LineWidth', 1.1);
    plot(ax, d.n_A(l, k0), d.at_A(l, k0), law{l}.mark, 'Color', law{l}.col, 'MarkerFaceColor', law{l}.col, 'MarkerSize', 5);
    hl(l) = plot(ax, NaN, NaN, [law{l}.line, law{l}.mark], 'Color', law{l}.col, 'MarkerFaceColor', law{l}.col, ...
        'LineWidth', 1.1, 'MarkerSize', 4.5);
end
xlim(ax, [4 4000]); ylim(ax, [1e-4 2]);
decades(ax, 'x', 1:3); decades(ax, 'y', -4:0);
xlabel(ax, 'number of steps $n$', S.L{:}); ylabel(ax, 'largest error', S.T{:});

ax = panel(fig, S, [x0(2) y0 w h], '(b)');
set(ax, 'XScale', 'log', 'YScale', 'log');
for l = 1:3
    plot(ax, d.kappa, d.min_A(l, :), law{l}.line, 'Color', law{l}.col, 'LineWidth', 1.1);
    plot(ax, p.kappa, p.smallest(l, :), '--', 'Color', law{l}.col, 'LineWidth', 1.1);
    plot(ax, d.kappa, d.at_A(l, :), law{l}.mark, 'Color', law{l}.col, 'MarkerFaceColor', law{l}.col, 'MarkerSize', 4.2);
end
xlim(ax, [0.0025 0.036]); ylim(ax, [1e-5 1]);
ax.XTick = [0.003 0.01 0.03]; ax.XTickLabel = {'0.003', '0.01', '0.03'}; ax.XMinorTick = 'off';
decades(ax, 'y', -5:0);
xlabel(ax, 'native error $\kappa$ (rad)', S.L{:}); ylabel(ax, 'smallest error over $n$', S.L{:});

ax = panel(fig, S, [x0(3) y0 w h], '(c)');
set(ax, 'YScale', 'log');
x = d.theta(:)' / pi - 1; m = (numel(x) - 1) / 2;                  % angles from -pi to pi
turn = @(y) [y(m + 1:end), y(2:m + 1)];
xline(ax, [-1 1] * 0.33, '-', 'Color', S.GREY, 'LineWidth', 0.6, 'Alpha', 1);
plot(ax, x, turn(d.th_none(:)'), S.none.line, 'Color', S.none.col, 'LineWidth', 1.0);
ha = plot(ax, x, turn(d.th_alt(:)'), S.alt.line, 'Color', S.alt.col, 'LineWidth', 1.0);
yline(ax, d.th_uniform, S.unif.line, 'Color', S.unif.col, 'LineWidth', 1.4, 'Alpha', 1);
plot(ax, x, turn(d.th_cycle(:)'), S.cycle.line, 'Color', S.cycle.col, 'LineWidth', 1.4);
y = turn(o.th_symmetric(:)');
hy = plot(ax, x, y, [S.sym.line, S.sym.mark], 'Color', S.sym.col, 'MarkerFaceColor', S.sym.col, 'LineWidth', 1.0, ...
    'MarkerSize', 3.6, 'MarkerIndices', 1:m / 8:2 * m + 1);
xlim(ax, [-1 1]); ylim(ax, [1e-4 1]);
ax.XTick = -1:0.5:1; ax.XTickLabel = {[char(8722), '1'], [char(8722), '0.5'], '0', '0.5', '1'};
decades(ax, 'y', -4:0);
xlabel(ax, 'turning angle per step $\vartheta/\pi$', S.L{:}); ylabel(ax, 'largest error', S.T{:});

topleg(ax, S, [hl, hy, ha, hs], {'no control', 'uniform phases', 'cycles', 'time-symmetric cycles', 'alternating phases', ...
    'splitting error only'}, [W / 2, H - 9], 6);
save_fig(fig, S, 'tac_design');
end

% ------------------------------------------------------------------------------------------------------------
function hardware(S)
% (a) first- and second-order response, (b) suppression by the additional phase, (c) error of m_s for three controls
d = load(fullfile(S.dir, 'tac_hardware.mat'));
f = load(fullfile(S.dir, 'tac_hardware_first.mat'));
W = 516; H = 165; y0 = 31; h = 108; w = 130; x0 = [47, 214, 384];
fig = newfig(W, H);

ax = panel(fig, S, [x0(1) y0 w h], '(a)');
yline(ax, 0, '-', 'Color', S.GREY, 'LineWidth', 0.6, 'Alpha', 1);
h1 = points(ax, S, (1:2) - 0.1, [d.odd(1, :); f.first(1, :)], 'o', S.BLUE);
h2 = points(ax, S, (1:2) + 0.1, d.even, 's', S.ORANGE);
xlim(ax, [0.5 2.5]); ylim(ax, [-0.04 0.1]);
ax.XTick = 1:2; ax.XTickLabel = {'none', 'uniform'}; ax.YTick = -0.04:0.02:0.1; ax.XGrid = 'off';
ax.YTickLabel = arrayfun(@(y) strrep(sprintf('%g', round(y, 2)), '-', char(8722)), ax.YTick, 'UniformOutput', false);
xlabel(ax, 'phase control', S.T{:}); ylabel(ax, 'response of leakage', S.T{:});
topleg(ax, S, [h1 h2], {'first order', 'second order'}, [x0(1) + w / 2 - 4, H - 9], 2);

ax = panel(fig, S, [x0(2) y0 w h], '(b)');
yline(ax, 1, '-', 'Color', S.GREY, 'LineWidth', 0.6, 'Alpha', 1);
hi = plot(ax, d.ideal_v, d.ideal_curve, '--', 'Color', S.BLUE, 'LineWidth', 1.0);
plot(ax, 0, 1, 'o', 'Color', S.BLUE, 'MarkerFaceColor', S.BLUE, 'MarkerSize', 4.5);
hL = points(ax, S, [1.6 6.4], d.ratio_field, 'o', S.BLUE);
hm = points(ax, S, 6.05, d.ratio_ms, 's', S.ORANGE);
hz = points(ax, S, 6.75, d.ratio_zz, '^', S.GREEN);
xlim(ax, [-0.25 7.25]); ylim(ax, [0 1.1]);
ax.XTick = 0:2:6; ax.YTick = 0:0.25:1; ax.YTickLabel = {'0', '0.25', '0.5', '0.75', '1'};
xlabel(ax, 'phase variance $v$', S.L{:}); ylabel(ax, 'relative response', S.T{:});
topleg(ax, S, [hL hi hm hz], {'$L$', '$L$, ideal', '$m_s$', '$C$'}, [x0(2) + w / 2, H - 9], 4, 'latex');

ax = panel(fig, S, [x0(3) y0 w h], '(c)');
ha = points(ax, S, (1:3) - 0.1, d.ms_raw(1:3, :), 'o', S.BLUE);
hp = points(ax, S, (1:3) + 0.1, d.ms_post(1:3, :), 's', S.ORANGE);
xlim(ax, [0.5 3.5]); ylim(ax, [0 0.7]);
ax.XTick = 1:3; ax.XTickLabel = {'none', 'walk', 'uniform'}; ax.XTickLabelRotation = 0; ax.YTick = 0:0.2:0.6; ax.XGrid = 'off';
ylabel(ax, 'error of $m_s$', S.L{:}); xlabel(ax, 'phase control', S.T{:});
topleg(ax, S, [ha hp], {'all shots', 'postselected'}, [x0(3) + w / 2, H - 9], 2);
save_fig(fig, S, 'tac_hardware');
end

% ------------------------------------------------------------------------------------------------------------
function S = style(outdir)
hex = @(h) sscanf(h(2:end), '%2x%2x%2x', [1 3]) / 255;
S.BLACK = [0 0 0]; S.BLUE = hex('#2a78d6'); S.ORANGE = hex('#eb6834'); S.GREEN = hex('#1baf7a');
S.NAVY = hex('#0d366b'); S.GREY = hex('#8a8984'); S.GRID = hex('#e4e3df');
mk = @(line, mark, col) struct('line', line, 'mark', mark, 'col', col);
S.none = mk('-', 'o', S.BLACK); S.walk = mk('-', 's', S.BLUE); S.unif = mk('-', '^', S.ORANGE);
S.alt = mk('-.', 'd', S.GREEN); S.cycle = mk('-', 's', S.BLUE); S.sym = mk('-', 'd', S.NAVY);
S.ORD = [hex('#86b6ef'); hex('#3987e5'); hex('#1c5cab'); hex('#0d366b')];   % ordered sweep of the dephasing rate
S.F = {'FontName', 'Times New Roman', 'FontSize', 9};
S.T = [S.F, {'Interpreter', 'tex', 'Color', [0 0 0]}];             % text without mathematics
S.L = [S.F, {'Interpreter', 'latex', 'Color', [0 0 0]}];           % any text with mathematics
S.dir = outdir;
end

function fig = newfig(W, H)
fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'points', 'Position', [50 50 W H]);
end

function ax = panel(fig, S, pos, name)
ax = axes(fig, 'Units', 'points', 'Position', pos);
hold(ax, 'on');
set(ax, S.F{:}, 'TickLabelInterpreter', 'tex', 'LabelFontSizeMultiplier', 1, 'TitleFontSizeMultiplier', 1, ...
    'XColor', [0 0 0], 'YColor', [0 0 0], 'LineWidth', 0.6, 'Box', 'off', 'TickDir', 'out', 'TickLength', [0.015 0.02], ...
    'XGrid', 'on', 'YGrid', 'on', 'GridColor', S.GRID, 'GridAlpha', 1, 'GridLineWidth', 0.5, 'XMinorGrid', 'off', ...
    'YMinorGrid', 'off', 'Layer', 'bottom');
if ~isempty(name)
    text(ax, -30, pos(4) + 9, name, 'Units', 'points', S.T{:}, 'HorizontalAlignment', 'left', 'VerticalAlignment', 'baseline');
end
end

function decades(ax, which, k)
% decade ticks with a true minus sign in the exponent
lab = arrayfun(@(e) ['10^{', strrep(sprintf('%d', e), '-', char(8722)), '}'], k, 'UniformOutput', false);
if which == 'x'
    ax.XTick = 10 .^ k; ax.XTickLabel = lab;
else
    ax.YTick = 10 .^ k; ax.YTickLabel = lab;
end
end

function h = points(ax, S, x, m, mark, col)
% rows of m: value, lower and upper end of the 95 % interval
h = errorbar(ax, x, m(:, 1), m(:, 1) - m(:, 2), m(:, 3) - m(:, 1), mark, 'Color', col, 'MarkerFaceColor', col, ...
    'MarkerSize', 4.5, 'LineWidth', 0.9, 'CapSize', 3);
end

function lg = topleg(ax, S, h, names, centre, ncol, interp)
% horizontal legend centred at the point "centre" (points, figure coordinates)
if nargin < 7, interp = 'tex'; end
lg = legend(ax, h, names, S.F{:}, 'Interpreter', interp, 'TextColor', [0 0 0], 'Box', 'off', 'NumColumns', ncol, ...
    'AutoUpdate', 'off');
lg.ItemTokenSize = [15 8];
drawnow;
lg.Units = 'points';
p = lg.Position;
lg.Position = [centre(1) - p(3) / 2, centre(2) - p(4) / 2, p(3), p(4)];
end

function save_fig(fig, S, name)
drawnow;
for ax = findall(fig, 'Type', 'axes')'                              % keep the y label clear of the tick labels
    if ~isempty(ax.YLabel.String)
        ax.YLabel.Units = 'points';
        ax.YLabel.Position(1) = ax.YLabel.Position(1) - 4;
    end
end
exportgraphics(fig, fullfile(S.dir, [name, '.pdf']), 'ContentType', 'vector', 'BackgroundColor', 'white', 'Padding', 'figure');
exportgraphics(fig, fullfile(S.dir, [name, '.png']), 'Resolution', 300, 'BackgroundColor', 'white', 'Padding', 'figure');
close(fig);
fprintf('%s\n', fullfile(S.dir, [name, '.pdf']));
end
