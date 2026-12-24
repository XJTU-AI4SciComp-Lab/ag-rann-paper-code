function z = Burgers1D(num_neuron,num_neuron_add,grad_random,makeFigure)
%BURGERS1D Viscous Burgers equation, Example 4 Case 2.
% Default: Figure 19 and final randomized row of Table 15. The third
% parameter selects either 0.1*gradient (0) or the uniform range (positive).
if nargin<1, num_neuron=2000; end
if nargin<2, num_neuron_add=2000; end
if nargin<3, grad_random=7; end
if nargin<4, makeFigure=true; end
validateattributes(grad_random,{'numeric'},{'scalar','real','finite','nonnegative'});
if grad_random==0, grad_random=NaN; end
oldpath=path;
restorePath=onCleanup(@()path(oldpath)); %#ok<NASGU>
addpath(fullfile(agrann.project_root(),'experiments','revised','burgers_sensitivity'),'-begin');
if ~makeFigure
    z=burgers_layer_fit(1,num_neuron,num_neuron_add,grad_random,false);
    return
end
[z,data]=burgers_layer_fit(1,num_neuron,num_neuron_add,grad_random,false);
it_err=data.errors;
err_pt=data.points;
X = reshape(err_pt(:, 1), 100, 100);
Y = reshape(err_pt(:, 2), 100, 100);

gcf = figure('Units', 'centimeter', 'Position', [5 5 30 15]);
set(gcf, 'renderer', 'painters')

subplot(2, 3, 1)
Draw2D(X, Y, data.exact);
zlim([-0.2 1.2])
view(2)
set(gca,'FontSize',10,'FontWeight','bold','linewidth',1);
V = data.initial;
title('exact solution')

subplot(2, 3, 2)
Draw2D(X, Y, V);
view(2)
set(gca,'FontSize',10,'FontWeight','bold','linewidth',1);
title('numerical solution')
subplot(2, 3, 3)
Draw2D(X, Y, abs(V - data.exact));
view(2)
set(gca,'FontSize',10,'FontWeight','bold','linewidth',1);
title('absolute error')

V = data.final;
subplot(2, 3, 5)
Draw2D(X, Y, V);
view(2)
set(gca,'FontSize',10,'FontWeight','bold','linewidth',1);
title('numerical solution')
subplot(2, 3, 6)
Draw2D(X, Y, abs(V - data.exact));
view(2)
set(gca,'FontSize',10,'FontWeight','bold','linewidth',1);
title('absolute error')

subplot(2, 3, 4)
hold on
p1 = plot(10:13, it_err(10:13),'Marker','o','Color',[0 0 1],'LineWidth',1);
p2 = plot(it_err(1:10),'Marker','o','Color',[1 0 0],'LineWidth',1);
set(gca,'yscale','log', 'FontSize',10,'FontWeight','bold','linewidth',1);
xlabel('iteration','FontSize',12,'fontname','Times','FontWeight','bold')
ylabel('relative L^{2} errors','FontSize',12,'fontname','Times','FontWeight','bold')
plot([10 10], [1e-10, 1], '--','Color',[0 0 0])
legend([p2, p1], 'RaNN', 'AG-RaNN','Location','southwest');
axis square

print(agrann.figure_file('ex3_case2.eps'), '-depsc2')

end
