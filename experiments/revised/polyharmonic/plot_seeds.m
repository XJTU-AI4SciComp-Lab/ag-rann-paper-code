function plot_seeds(pdfFile,seedsFile)
%PLOT_SEEDS Recreate Figure 15 from the 100 computed relative L2 errors.
%   Defaults use results/polyharmonic/seeds.csv and figures/generated/.
%   Pass an explicit seedsFile to redraw an archived sweep without solving.
if nargin < 1 || isempty(pdfFile)
    pdfFile = agrann.figure_file('ex2_seed_errors.pdf');
end
if nargin < 2 || isempty(seedsFile)
    seedsFile = fullfile(agrann.project_root(),'results','polyharmonic','seeds.csv');
end
assert(isfile(seedsFile), 'Run run_poly_seeds first or supply a CSV of the 100 errors.');
T = readtable(seedsFile);
P = [1 2 4 6 8];
seeds = (1:20)';
assert(height(T)==numel(P)*numel(seeds), 'Expected 100 measurements.');
assert(all(isfinite(T.relative_L2_error) & T.relative_L2_error>0), ...
    'All relative L2 errors must be finite and positive.');
errors = zeros(numel(seeds),numel(P));
for j=1:numel(P)
    rows = sortrows(T(T.P==P(j),:),'seed');
    assert(isequal(rows.seed,seeds),'Missing or duplicate seed for P=%d.',P(j))
    errors(:,j) = rows.relative_L2_error;
end

% Each point is a distinct run. The small horizontal offsets separate the
% two overlapping series without changing their error values.
offset = [0 0 -0.15 0.15 0];
symbols = {'o','s','^','d','+'};
colors = [37 88 154; 172 86 38; 0 121 105; 136 73 148; 163 52 72]/255;
sizes = [4.6 4.4 5.2 4.8 6.0];
font = 'Times New Roman';
fig = figure('Visible','off','Color','w','Units','points', ...
    'Position',[60 60 488 238],'Name','Example 2: random initializations', ...
    'NumberTitle','off','MenuBar','none','ToolBar','none');
cleanup = onCleanup(@()close(fig));
ax = axes('Parent',fig,'Units','normalized','Position',[.105 .15 .875 .742], ...
    'Color','w','FontName',font,'FontSize',10,'LineWidth',.7, ...
    'XColor',[.1 .1 .1],'YColor',[.1 .1 .1],'Box','on','TickDir','out', ...
    'TickLength',[.006 .006],'XLim',[.5 20.5],'XTick',1:20, ...
    'YScale','log','YLim',[1e-10 1e-3],'YTick',10.^(-10:-3), ...
    'YMinorTick','off','XGrid','on','YGrid','on','YMinorGrid','off', ...
    'GridColor',[.45 .5 .55],'GridAlpha',.25,'GridLineStyle','-');
hold(ax,'on')
h = gobjects(1,numel(P));
for j=1:numel(P)
    h(j) = semilogy(ax,seeds+offset(j),errors(:,j),'LineStyle','none', ...
        'Marker',symbols{j},'MarkerSize',sizes(j),'Color',colors(j,:), ...
        'MarkerFaceColor',colors(j,:),'LineWidth',.6, ...
        'DisplayName',sprintf('\\itP\\rm = %d',P(j)));
end
h(end).LineWidth = 1.5;
xlabel(ax,'Random seed','FontName',font,'FontSize',11.5)
ylabel(ax,'Relative {\itL}^2 error','Interpreter','tex','FontName',font,'FontSize',11.5)
lgd = legend(ax,h,'Orientation','horizontal','Box','off','FontName',font, ...
    'TextColor',[.1 .1 .1],'FontSize',11,'Interpreter','tex','Units','normalized');
lgd.ItemTokenSize = [17 11];
drawnow
sz = lgd.Position(3:4);
lgd.Position = [.5425-sz(1)/2 .949-sz(2)/2 sz];
drawnow
assert(strcmp(ax.YScale,'log') && isequal(vertcat(h.YData),errors.'))
[folder,stem] = fileparts(char(pdfFile));
savefig(fig,fullfile(folder,[stem '.fig']))
exportgraphics(fig,pdfFile,'ContentType','vector','BackgroundColor','white', ...
    'Padding','figure')
fprintf('Figure 15: %d points across %d orders. Wrote %s\n',numel(errors),numel(P),pdfFile)
end
