import scipy.io as sio
import numpy as np
from scipy.sparse import issparse

datasets = ['Animal', 'NUS', '100Leaves', 'Caltech101-all_fea', 'CCV', 'BDGP_fea', 'BBCSport', 'BDGP_fea']
data_path = './data'

for dataset in datasets:
    print("=" * 80)
    print(f"数据集: {dataset}")
    print("=" * 80)
    
    try:
        mat = sio.loadmat(f'{data_path}/{dataset}.mat')
        keys = [k for k in mat.keys() if not k.startswith('__')]
        
        print(f"所有键: {keys}\n")
        
        for key in keys:
            val = mat[key]
            print(f"键名: '{key}'")
            print(f"  类型: {type(val)}")
            print(f"  shape: {val.shape}")
            print(f"  dtype: {val.dtype}")
            
            # 如果是cell array
            if val.dtype == 'object':
                print(f"  >>> 这是Cell Array，检查内部结构:")
                for i in range(min(val.shape[0], 3)):
                    for j in range(min(val.shape[1], 10)):
                        item = val[i, j]
                        if item is not None and isinstance(item, np.ndarray):
                            sparse_info = " (稀疏)" if issparse(item) else ""
                            print(f"      [{i},{j}]: shape={item.shape}, dtype={item.dtype}{sparse_info}")
            
            # 如果可能是标签
            if 'label' in key.lower() or 'truth' in key.lower() or 'Y' in key:
                if val.dtype != 'object':
                    flat = val.flatten()
                    print(f"  >>> 可能是标签: 唯一值数={len(np.unique(flat))}, 范围=[{flat.min()}, {flat.max()}]")
            
            print()
        
    except Exception as e:
        print(f"错误: {e}\n")
    
    print()