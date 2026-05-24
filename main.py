"""
消融实验：Block层数 (5, 8)
数据集：BBCSport, NGs
5种消融模式测试
"""
from main_new import load_multiview_data, clustering_metrics, my_svd
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from datetime import datetime
import gc
import traceback

try:
    from torch.cuda.amp import autocast, GradScaler
    AMP_AVAILABLE = True
except ImportError:
    AMP_AVAILABLE = False

# ==================== 配置 ====================
DATASETS = ['BBCSport', 'NGs']        # 两个数据集
BLOCKS_LIST = [5, 8]                  # Block层数
EPOCHS = 100                          # 训练轮数
DATA_PATH = './data'                  # 数据路径

# 固定参数
LR = 0.001
LAMBDA_PARAM = 0.1
GAMMA_PARAM = 15.0
ALPHA_PARAM = 0.1

# 消融模式
ABLATION_MODES = [
    ('full', '完整模型 (Baseline)'),
    ('no_sparsity', 'w/o Sparsity (去掉软阈值)'),
    ('no_noise', 'w/o Noise Module (禁用噪声模块)'),
    ('no_tensor', 'w/o Tensor Module (禁用张量低秩模块)'),
    ('no_anchor', 'w/o Anchor Module (禁用锚点更新模块)')
]
# ==============================================


def clear_gpu_memory():
    """清理GPU显存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ==================== 支持消融的模型 ====================
class ESTMC_Ablation(nn.Module):
    """
    支持消融实验的 ESTMC 模型
    
    ablation_mode:
        - 'full': 完整模型
        - 'no_sparsity': 去掉软阈值
        - 'no_noise': 禁用噪声模块
        - 'no_tensor': 禁用张量模块
        - 'no_anchor': 禁用锚点更新模块
    """
    
    def __init__(self, n, t, l, m, d_list, blocks=2, lambda_param=0.1, 
                 gamma_param=1.0, alpha_param=0.01, device='cuda',
                 ablation_mode='full'):
        super(ESTMC_Ablation, self).__init__()
        
        self.n = n
        self.t = t
        self.l = l
        self.m = m
        self.d_list = d_list
        self.blocks = blocks
        self.device = device
        self.ablation_mode = ablation_mode
        
        self.We_list = nn.ModuleList([
            nn.Linear(d_v, t, bias=False) for d_v in d_list
        ])
        
        self.gamma = nn.Parameter(torch.tensor(gamma_param), requires_grad=True)
        self.lambda_noise = nn.Parameter(torch.tensor(lambda_param), requires_grad=True)
        self.alpha = nn.Parameter(torch.tensor(alpha_param), requires_grad=True)
        
        for we in self.We_list:
            nn.init.xavier_uniform_(we.weight)
        
        self.initialized = False
    
    def initialize_variables(self, X_list):
        self.Z_anc_list = [torch.zeros(self.n, self.t, device=self.device) for _ in range(self.m)]
        self.E_list = [torch.zeros_like(X_v) for X_v in X_list]
        self.Y_list = [torch.zeros_like(X_v) for X_v in X_list]
        self.G_tensor = torch.zeros(self.t, self.m, self.n, device=self.device)
        self.W_tensor = torch.zeros(self.t, self.m, self.n, device=self.device)
        self.A = self._orthogonalize(torch.randn(self.t, self.l, device=self.device))
        self.P_list = [self._orthogonalize(torch.randn(self.l, d, device=self.device)) for d in self.d_list]
        
        # 保存初始锚点矩阵 (用于 no_anchor 消融)
        self.A_init = self.A.clone().detach()
        self.P_list_init = [P.clone().detach() for P in self.P_list]
        
        self.initialized = True
    
    def _orthogonalize(self, M):
        M_float = M.float()
        U, _, Vt = torch.linalg.svd(M_float, full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def soft_threshold(self, x, threshold):
        """软阈值函数"""
        if self.ablation_mode == 'no_sparsity':
            # 消融: 不做软阈值，直接返回
            return x
        return F.selu(x - threshold) - F.selu(-x - threshold)
    
    def represent_module_anc(self, X_list, G_v_list, E_list, Y_list, W_v_list):
        """模块1: 表示模块"""
        Z_anc_new = []
        alpha_val = F.softplus(self.alpha)
        
        for v in range(self.m):
            input_combined = X_list[v] - E_list[v] + Y_list[v]
            term1 = self.We_list[v](input_combined)
            Q_v = 0.5 * (term1 + G_v_list[v] - W_v_list[v])
            Z_v_anc = self.soft_threshold(Q_v, alpha_val)
            Z_anc_new.append(Z_v_anc)
        return Z_anc_new
    
    def noise_module(self, X_list, Z_anc_list, A, P_list):
        """模块2: 噪声模块"""
        if self.ablation_mode == 'no_noise':
            # 消融: 返回全零噪声
            return [torch.zeros_like(X_v) for X_v in X_list]
        
        E_new = []
        lambda_val = F.softplus(self.lambda_noise)
        
        for v in range(self.m):
            E_hat = X_list[v] - Z_anc_list[v] @ A @ P_list[v]
            col_norms = torch.norm(E_hat, p=2, dim=0, keepdim=True)
            scale = torch.clamp(1.0 - lambda_val / (col_norms + 1e-10), min=0.0)
            E_v = E_hat * scale
            E_new.append(E_v)
        return E_new
    
    def tensor_module(self, Z_anc_list, W_tensor):
        """模块3: 张量低秩模块"""
        Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
        
        if self.ablation_mode == 'no_tensor':
            # 消融: 返回全零张量 (不施加低秩约束)
            return torch.zeros_like(Z_anc_tensor)
        
        gamma = F.softplus(self.gamma)
        Q = Z_anc_tensor + W_tensor
        G_new = self._tensor_soft_threshold_batched(Q, gamma)
        return G_new
    
    def _tensor_soft_threshold_batched(self, Q, tau):
        original_dtype = Q.dtype
        Q = Q.float()
        
        Q_f = torch.fft.fft(Q, dim=2)
        t, m, n = Q.shape
        
        Q_f_batch = Q_f.permute(2, 0, 1)
        U, S, Vh = torch.linalg.svd(Q_f_batch, full_matrices=False)
        S_thresh = torch.clamp(S - tau, min=0.0)
        G_f_batch = U @ (S_thresh.unsqueeze(-1) * Vh)
        G_f = G_f_batch.permute(1, 2, 0)
        G = torch.fft.ifft(G_f, dim=2).real
        return G.to(original_dtype)
    
    def anchor_module_P(self, Z_anc_list, X_list, Y_list, E_list, A):
        """模块4a: 锚点P更新"""
        if self.ablation_mode == 'no_anchor':
            # 消融: 不更新，返回初始值
            return self.P_list_init
        
        P_new = []
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            N_v = A.t() @ Z_anc_list[v].t() @ term
            P_v = self._svd_proj(N_v)
            P_new.append(P_v)
        return P_new
    
    def anchor_module_A(self, Z_anc_list, X_list, Y_list, E_list, P_list):
        """模块4b: 锚点A更新"""
        if self.ablation_mode == 'no_anchor':
            # 消融: 不更新，返回初始值
            return self.A_init
        
        M = torch.zeros(self.t, self.l, device=self.device)
        for v in range(self.m):
            term = X_list[v] + Y_list[v] - E_list[v]
            M = M + Z_anc_list[v].t() @ term @ P_list[v].t()
        A_new = self._svd_proj(M)
        return A_new
    
    def _svd_proj(self, M):
        M_float = M.float()
        U, _, Vt = torch.linalg.svd(M_float, full_matrices=False)
        return (U @ Vt).to(M.dtype)
    
    def update_multipliers(self, X_list, Z_anc_list, Z_anc_tensor, E_list, G_tensor, A, P_list, Y_list, W_tensor):
        Y_new = []
        for v in range(self.m):
            residual = X_list[v] - Z_anc_list[v] @ A @ P_list[v] - E_list[v]
            Y_new.append(Y_list[v] + residual)
        W_new = W_tensor + (Z_anc_tensor - G_tensor)
        return Y_new, W_new
    
    def forward(self, X_list):
        if not self.initialized:
            self.initialize_variables(X_list)
        
        Z_anc_list = self.Z_anc_list
        E_list = self.E_list
        G_tensor = self.G_tensor
        A = self.A
        P_list = self.P_list
        Y_list = self.Y_list
        W_tensor = self.W_tensor
        
        for layer in range(self.blocks):
            G_v_list = [G_tensor[:, v, :].t() for v in range(self.m)]
            W_v_list = [W_tensor[:, v, :].t() for v in range(self.m)]
            
            # 模块1: 表示模块 (含软阈值)
            Z_anc_list = self.represent_module_anc(X_list, G_v_list, E_list, Y_list, W_v_list)
            
            # 模块2: 噪声模块
            E_list = self.noise_module(X_list, Z_anc_list, A, P_list)
            
            Z_anc_tensor = torch.stack([Z.t() for Z in Z_anc_list], dim=1)
            
            # 模块3: 张量低秩模块
            G_tensor = self.tensor_module(Z_anc_list, W_tensor)
            
            # 模块4: 锚点模块
            P_list = self.anchor_module_P(Z_anc_list, X_list, Y_list, E_list, A)
            A = self.anchor_module_A(Z_anc_list, X_list, Y_list, E_list, P_list)
            
            # 更新拉格朗日乘子
            Y_list, W_tensor = self.update_multipliers(
                X_list, Z_anc_list, Z_anc_tensor, E_list, G_tensor, A, P_list, Y_list, W_tensor
            )
        
        return Z_anc_list, A, P_list
    
    def get_clustering_representation(self, Z_anc_list, n_clusters):
        Sbar = torch.cat([Z.t() for Z in Z_anc_list], dim=0)
        Sbar_T = Sbar.t()
        F_mat, S, V = my_svd(Sbar_T, n_clusters)
        F_normalized = F_mat / (torch.norm(F_mat, p=2, dim=1, keepdim=True) + 1e-10)
        return F_normalized


def run_experiment(dataset, blocks, ablation_mode, log_file):
    """单次实验：指定数据集、blocks和消融模式"""
    clear_gpu_memory()
    
    X_list, labels, n_clusters = load_multiview_data(DATA_PATH, dataset)
    
    n, m = X_list[0].shape[0], len(X_list)
    d_list = [X.shape[1] for X in X_list]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = AMP_AVAILABLE and device.type == 'cuda'
    
    model = ESTMC_Ablation(
        n=n, t=n_clusters, l=n_clusters, m=m, d_list=d_list,
        blocks=blocks, lambda_param=LAMBDA_PARAM, gamma_param=GAMMA_PARAM,
        alpha_param=ALPHA_PARAM, device=device, ablation_mode=ablation_mode
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    X_list = [X.to(device) for X in X_list]
    criterion = nn.MSELoss()
    scaler = GradScaler() if use_amp else None
    
    best_acc, best_metrics, best_epoch = 0, None, 0
    nan_count = 0
    last_valid_metrics = None
    
    header = f"\n{'─'*70}\n[{dataset}] Blocks={blocks}, Mode={ablation_mode}\n{'─'*70}"
    print(header)
    log_file.write(header + '\n')
    
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        
        try:
            if use_amp:
                with autocast():
                    Z_anc_list, A, P_list = model(X_list)
                    loss = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list[v]) for v in range(m))
                
                # NaN检测
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count >= 5:
                        log_line = f"[!] 连续5次NaN/Inf，提前终止"
                        print(log_line)
                        log_file.write(log_line + '\n')
                        break
                    continue
                
                nan_count = 0
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                Z_anc_list, A, P_list = model(X_list)
                loss = sum(criterion(Z_anc_list[v] @ A @ P_list[v], X_list[v]) for v in range(m))
                
                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    if nan_count >= 5:
                        log_line = f"[!] 连续5次NaN/Inf，提前终止"
                        print(log_line)
                        log_file.write(log_line + '\n')
                        break
                    continue
                
                nan_count = 0
                loss.backward()
                optimizer.step()
            
            # 每个epoch评估
            model.eval()
            with torch.no_grad():
                Z_anc_eval, _, _ = model(X_list)
                F_repr = model.get_clustering_representation(Z_anc_eval, n_clusters)
            
            # NaN检测
            if torch.isnan(F_repr).any():
                log_line = f"Epoch {epoch+1:2d}/{EPOCHS} | [!] 表示含NaN，跳过"
                print(log_line)
                log_file.write(log_line + '\n')
                continue
            
            F_np = F_repr.cpu().numpy()
            labels_pred = KMeans(n_clusters=n_clusters, max_iter=100, n_init=10, random_state=5489).fit_predict(F_np)
            metrics = clustering_metrics(labels, labels_pred)
            last_valid_metrics = metrics
            
            is_best = metrics['ACC'] > best_acc
            best_marker = " ★" if is_best else ""
            
            log_line = f"Epoch {epoch+1:2d}/{EPOCHS} | Loss: {loss.item():.6f} | ACC: {metrics['ACC']:6.2f}% | NMI: {metrics['NMI']:6.2f}% | ARI: {metrics['ARI']:6.2f}%{best_marker}"
            print(log_line)
            log_file.write(log_line + '\n')
            
            if is_best:
                best_acc, best_metrics, best_epoch = metrics['ACC'], metrics.copy(), epoch + 1
        
        except RuntimeError as e:
            nan_count += 1
            log_line = f"Epoch {epoch+1:2d}/{EPOCHS} | [RuntimeError] {str(e)[:50]}..."
            print(log_line)
            log_file.write(log_line + '\n')
            if nan_count >= 5:
                log_line = f"[!] 连续5次错误，提前终止"
                print(log_line)
                log_file.write(log_line + '\n')
                break
            continue
    
    # 如果没有最佳结果但有有效结果
    if best_metrics is None and last_valid_metrics is not None:
        best_metrics = last_valid_metrics
        best_epoch = EPOCHS
        log_line = f"[!] 无最佳结果，使用最后有效结果"
        print(log_line)
        log_file.write(log_line + '\n')
    
    if best_metrics:
        summary = f">>> 最佳: Epoch {best_epoch}, ACC={best_metrics['ACC']:.2f}%, NMI={best_metrics['NMI']:.2f}%, ARI={best_metrics['ARI']:.2f}%"
    else:
        summary = f">>> 失败: 无有效结果"
    print(summary)
    log_file.write(summary + '\n')
    log_file.flush()
    
    # 清理显存
    del model, optimizer, scaler, criterion
    try:
        del Z_anc_list, A, P_list, Z_anc_eval, F_repr
    except:
        pass
    for x in X_list:
        del x
    clear_gpu_memory()
    
    return best_metrics, best_epoch


def main():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'ablation_study_{timestamp}.log'
    
    # 结果存储: results[dataset][blocks][mode]
    results = {d: {b: {} for b in BLOCKS_LIST} for d in DATASETS}
    
    with open(log_filename, 'w', encoding='utf-8') as log_file:
        header = f"""{'='*70}
消融实验
数据集: {DATASETS}
Blocks: {BLOCKS_LIST}
Epochs: {EPOCHS}
消融模式: {[m[0] for m in ABLATION_MODES]}
开始时间: {timestamp}
{'='*70}
"""
        print(header)
        log_file.write(header)
        
        for dataset in DATASETS:
            dataset_header = f"\n{'#'*70}\n# 数据集: {dataset}\n{'#'*70}"
            print(dataset_header)
            log_file.write(dataset_header + '\n')
            
            for blocks in BLOCKS_LIST:
                blocks_header = f"\n{'='*70}\n[{dataset}] Blocks = {blocks}\n{'='*70}"
                print(blocks_header)
                log_file.write(blocks_header + '\n')
                
                for mode, desc in ABLATION_MODES:
                    try:
                        best_metrics, best_epoch = run_experiment(dataset, blocks, mode, log_file)
                        if best_metrics:
                            results[dataset][blocks][mode] = {
                                'ACC': best_metrics['ACC'], 
                                'NMI': best_metrics['NMI'], 
                                'ARI': best_metrics['ARI'], 
                                'epoch': best_epoch,
                                'status': 'success'
                            }
                        else:
                            results[dataset][blocks][mode] = {
                                'ACC': None, 'NMI': None, 'ARI': None, 
                                'epoch': None, 'status': 'failed'
                            }
                    except Exception as e:
                        error_msg = f"[异常] [{dataset}, blocks={blocks}, mode={mode}]: {e}"
                        print(error_msg)
                        log_file.write(error_msg + '\n')
                        log_file.write(traceback.format_exc() + '\n')
                        results[dataset][blocks][mode] = {
                            'ACC': None, 'NMI': None, 'ARI': None, 
                            'epoch': None, 'status': f'exception: {str(e)[:30]}'
                        }
                        clear_gpu_memory()
        
        # ==================== 汇总表格 ====================
        summary = f"\n\n{'='*70}\n汇总结果\n{'='*70}\n"
        
        for dataset in DATASETS:
            summary += f"\n【{dataset}】\n"
            summary += f"{'Mode':<25}{'Blocks=5':>25}{'Blocks=8':>25}\n"
            summary += f"{'':<25}{'ACC':>8}{'NMI':>8}{'ARI':>9}{'ACC':>8}{'NMI':>8}{'ARI':>9}\n"
            summary += f"{'-'*75}\n"
            
            # 获取baseline结果用于计算差值
            baseline_5 = results[dataset][5].get('full', {}).get('ACC', 0) or 0
            baseline_8 = results[dataset][8].get('full', {}).get('ACC', 0) or 0
            
            for mode, desc in ABLATION_MODES:
                row = f"{mode:<25}"
                
                for blocks in BLOCKS_LIST:
                    r = results[dataset][blocks].get(mode, {})
                    if r.get('ACC') is not None:
                        baseline = baseline_5 if blocks == 5 else baseline_8
                        delta = r['ACC'] - baseline if mode != 'full' and baseline > 0 else 0
                        delta_str = f"({delta:+.1f})" if mode != 'full' else ""
                        row += f"{r['ACC']:>8.2f}{r['NMI']:>8.2f}{r['ARI']:>9.2f}"
                    else:
                        row += f"{'N/A':>8}{'N/A':>8}{'N/A':>9}"
                
                summary += row + "\n"
            
            summary += f"{'-'*75}\n"
        
        print(summary)
        log_file.write(summary)
        
        # ==================== LaTeX 表格 ====================
        latex = f"\n\n{'='*70}\nLaTeX 表格\n{'='*70}\n"
        latex += """
% 消融实验结果表格
\\begin{table}[h]
\\centering
\\caption{Ablation Study Results}
\\begin{tabular}{l|ccc|ccc}
\\hline
\\multirow{2}{*}{Method} & \\multicolumn{3}{c|}{Blocks=5} & \\multicolumn{3}{c}{Blocks=8} \\\\
 & ACC & NMI & ARI & ACC & NMI & ARI \\\\
\\hline
"""
        
        for dataset in DATASETS:
            latex += f"\\multicolumn{{7}}{{c}}{{\\textbf{{{dataset}}}}} \\\\\n\\hline\n"
            
            for mode, desc in ABLATION_MODES:
                # 简化描述用于LaTeX
                short_desc = desc.split('(')[0].strip()
                row = f"{short_desc:<30}"
                
                for blocks in BLOCKS_LIST:
                    r = results[dataset][blocks].get(mode, {})
                    if r.get('ACC') is not None:
                        row += f" & {r['ACC']:.2f} & {r['NMI']:.2f} & {r['ARI']:.2f}"
                    else:
                        row += " & - & - & -"
                
                row += " \\\\"
                latex += row + "\n"
            
            latex += "\\hline\n"
        
        latex += """\\end{tabular}
\\end{table}
"""
        
        print(latex)
        log_file.write(latex)
        
        # ==================== Markdown 表格 ====================
        md = f"\n\n{'='*70}\nMarkdown 表格\n{'='*70}\n"
        
        for dataset in DATASETS:
            md += f"\n### {dataset}\n\n"
            md += "| Method | Blocks=5 ACC | Blocks=5 NMI | Blocks=5 ARI | Blocks=8 ACC | Blocks=8 NMI | Blocks=8 ARI |\n"
            md += "|--------|-------------|-------------|-------------|-------------|-------------|-------------|\n"
            
            for mode, desc in ABLATION_MODES:
                row = f"| {mode} |"
                for blocks in BLOCKS_LIST:
                    r = results[dataset][blocks].get(mode, {})
                    if r.get('ACC') is not None:
                        row += f" {r['ACC']:.2f} | {r['NMI']:.2f} | {r['ARI']:.2f} |"
                    else:
                        row += " - | - | - |"
                md += row + "\n"
        
        print(md)
        log_file.write(md)
        
        end_msg = f"\n✅ 完成！日志: {log_filename}\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        print(end_msg)
        log_file.write(end_msg)
    
    print(f"\n✅ 完成！日志: {log_filename}")


if __name__ == '__main__':
    main()