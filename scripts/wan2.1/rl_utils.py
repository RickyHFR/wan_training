
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
import os


def latent_spherical_projection(x):
    """
    对输入的 latent 特征进行球面投影（L2 归一化）。
    x: [Batch, Tokens, Dim] 或者其他可展平的张量
    返回: [N, Dim] 的张量，其中 N 是所有 token 的总数，每个向量的 L2 范数为 1。
    """
    dim = x.shape[-1]
    # 将输入张量展平为 [总样本数, 特征维度]
    flattened_x = x.reshape(-1, dim)
    
    # L2 归一化，将每个向量投影到单位球面上
    projected_x = F.normalize(flattened_x, p=2, dim=1)
    
    return projected_x

# def visualize_clusters_and_save(projected_data, save_path="latent_clusters.png"):
#     """
#     使用 t-SNE 降维并可视化聚类，然后将图表保存为图片。
#     projected_data: 经过球面投影的 PyTorch 张量。
#     save_path: 图片保存的路径和文件名。
#     """
#     # 将 PyTorch 张量转换为 NumPy 数组
#     data_np = projected_data.detach().cpu().numpy()
    
#     # 使用 t-SNE 降维到 2 维
#     # perplexity 参数对结果影响较大，可以尝试不同值 (5-50)
#     tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
#     print("开始 t-SNE 降维，这可能需要一些时间...")
#     embeddings_2d = tsne.fit_transform(data_np)
#     print("t-SNE 降维完成。")
    
#     # 绘图
#     plt.figure(figsize=(10, 8))
#     plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
#                 alpha=0.7, # 设置点透明度
#                 s=20,      # 设置点的大小
#                 c='skyblue', # 设置点颜色
#                 edgecolors='gray' # 设置点边缘颜色
#                )
    
#     plt.title("Latent Space Visualization (t-SNE after Spherical Projection)", fontsize=16)
#     plt.xlabel("t-SNE Dimension 1", fontsize=12)
#     plt.ylabel("t-SNE Dimension 2", fontsize=12)
#     plt.grid(True, linestyle='--', alpha=0.6)
#     plt.colorbar(label='Sample Index (for reference, no explicit clustering)') # 添加颜色条示意
    
#     # 确保保存目录存在
#     os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
#     plt.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close() # 关闭图表，释放内存
#     print(f"聚类可视化图片已保存到: {os.path.abspath(save_path)}")



def visualize_clusters_and_save(projected_data, save_path="latent_clusters.png"):
    """
    使用 UMAP（GPU 优先）降维并可视化聚类，然后将图表保存为图片。
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    data_np = projected_data.detach().cpu().numpy()

    print("开始 UMAP 降维...")

    try:
        # GPU UMAP
        import cupy as cp
        from cuml.manifold import UMAP

        print("使用 GPU UMAP (cuML)")
        data_cp = cp.asarray(data_np)

        umap_model = UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            random_state=42
        )

        embeddings_2d = umap_model.fit_transform(data_cp)
        embeddings_2d = cp.asnumpy(embeddings_2d)

    except Exception as e:
        # CPU fallback
        print(f"GPU 不可用，回退到 CPU UMAP: {e}")
        import umap

        umap_model = umap.UMAP(
            n_components=2,
            n_neighbors=15,
            min_dist=0.1,
            random_state=42
        )

        embeddings_2d = umap_model.fit_transform(data_np)

    print("UMAP 降维完成。")

    # 绘图
    plt.figure(figsize=(10, 8))
    plt.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        alpha=0.7,
        s=20,
        c='skyblue'
    )

    plt.title("Latent Space Visualization (UMAP after Spherical Projection)", fontsize=16)
    plt.xlabel("UMAP Dimension 1", fontsize=12)
    plt.ylabel("UMAP Dimension 2", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)

    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"聚类可视化图片已保存到: {os.path.abspath(save_path)}")