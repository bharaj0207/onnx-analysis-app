import numpy as np
import pandas as pd
import onnx
from onnx import numpy_helper

def extract_weights_from_onnx(model_path):
    """Extract weights and biases from ONNX model"""
    model = onnx.load(model_path)
    weights_dict = {}
    
    for initializer in model.graph.initializer:
        weight_name = initializer.name
        weight_array = numpy_helper.to_array(initializer)
        if len(weight_array.shape) >= 1:  
            weights_dict[weight_name] = weight_array
            
    return weights_dict

def calculate_statistics(weights):
    """Calculate comprehensive statistics for parameters"""
    flat_weights = weights.flatten()
    if flat_weights.size == 0:
        return {}
        
    stats_dict = {
        'mean': float(np.mean(flat_weights)),
        'std': float(np.std(flat_weights)),
        'min': float(np.min(flat_weights)),
        'max': float(np.max(flat_weights)),
        'median': float(np.median(flat_weights)),
        'shape': weights.shape,
        'total_params': flat_weights.size
    }
    
    mean_val = stats_dict['mean']
    std_val = stats_dict['std']
    
    three_sigma_lower = mean_val - 3 * std_val
    three_sigma_upper = mean_val + 3 * std_val
    six_sigma_lower = mean_val - 6 * std_val
    six_sigma_upper = mean_val + 6 * std_val
    
    outliers_3sigma = flat_weights[(flat_weights < three_sigma_lower) | (flat_weights > three_sigma_upper)]
    outliers_6sigma = flat_weights[(flat_weights < six_sigma_lower) | (flat_weights > six_sigma_upper)]
    
    stats_dict['outliers_3sigma_count'] = len(outliers_3sigma)
    stats_dict['outliers_3sigma_percent'] = len(outliers_3sigma) / len(flat_weights) * 100
    stats_dict['outliers_6sigma_count'] = len(outliers_6sigma)
    stats_dict['outliers_6sigma_percent'] = len(outliers_6sigma) / len(flat_weights) * 100
    
    # Kurtosis, Bin Collapse, Outlier Ratio
    if std_val < 1e-9:
        kurt, out_r, bin_c = 0.0, 0.0, 1.0
    else:
        kurt = float(np.mean(((flat_weights - mean_val) / std_val) ** 4) - 3.0)
        out_r = float(np.sum(np.abs(flat_weights - mean_val) > 6 * std_val)) / flat_weights.size
        q25, q75 = np.percentile(flat_weights, [25, 75])
        rng = float(np.max(flat_weights) - np.min(flat_weights))
        bin_c = float((q75 - q25) / rng) if rng > 0 else 1.0
        
    stats_dict['kurtosis'] = kurt
    stats_dict['outlier_ratio'] = out_r
    stats_dict['bin_collapse'] = bin_c
    
    epsilon = 1e-6
    sparsity = np.sum(np.abs(flat_weights) < epsilon) / len(flat_weights) * 100
    stats_dict['sparsity'] = sparsity
    
    return stats_dict

def compare_statistics(stats1, stats2):
    """Compare basic statistics between two models"""
    comparison = {}
    for key in stats1:
        if key in ['shape', 'total_params']:
            continue
        if isinstance(stats1[key], (int, float)):
            diff = stats2[key] - stats1[key]
            comparison[f"{key}_diff"] = diff
    return comparison

def calculate_error_metrics(w1, w2):
    """Calculate MSE, NMSE, and SQNR between two parameter tensors"""
    if w1.shape != w2.shape:
        return {'mse': None, 'nmse': None, 'sqnr': None}
    
    diff = w1.flatten() - w2.flatten()
    mse = np.mean(diff ** 2)
    sig_power = np.mean(w1.flatten() ** 2)
    nmse = mse / (sig_power + 1e-10) 
    
    if mse == 0:
        sqnr = 100.0  # Perfect match
    else:
        sqnr = 10 * np.log10(sig_power / mse + 1e-10)
    
    return {'mse': float(mse), 'nmse': float(nmse), 'sqnr': float(sqnr)}

def calculate_global_errors(weights_dict1, weights_dict2, common_layers):
    """Calculate NMSE for all common layers for the global chart"""
    errors = []
    for layer in common_layers:
        w1 = weights_dict1[layer]
        w2 = weights_dict2[layer]
        metrics = calculate_error_metrics(w1, w2)
        
        # Only include if shapes matched and calculation was successful
        if metrics['nmse'] is not None:
            errors.append({
                'Layer': layer,
                'NMSE': metrics['nmse']
            })
    return pd.DataFrame(errors)

def get_per_channel_stats_and_errors(w1, w2=None):
    """Get per-channel statistics and optionally MSE/NMSE for multi-dim layers"""
    if len(w1.shape) < 2:
        return None
    
    calc_errors = w2 is not None and w1.shape == w2.shape
    channel_stats = []
    
    if len(w1.shape) == 4:  # Convolutional layer (N, C, H, W)
        for i in range(w1.shape[1]):
            c1 = w1[:, i, :, :].flatten()
            stats = {
                'channel': i,
                'mean': float(np.mean(c1)),
                'std': float(np.std(c1)),
                'min': float(np.min(c1)),
                'max': float(np.max(c1))
            }
            if calc_errors:
                c2 = w2[:, i, :, :].flatten()
                mse = np.mean((c1 - c2)**2)
                stats['mse'] = float(mse)
                stats['nmse'] = float(mse / (np.mean(c1**2) + 1e-10))
            channel_stats.append(stats)
            
    elif len(w1.shape) == 2:  # Linear layer (N, M)
        for i in range(w1.shape[1]):
            c1 = w1[:, i].flatten()
            stats = {
                'channel': i,
                'mean': float(np.mean(c1)),
                'std': float(np.std(c1)),
                'min': float(np.min(c1)),
                'max': float(np.max(c1))
            }
            if calc_errors:
                c2 = w2[:, i].flatten()
                mse = np.mean((c1 - c2)**2)
                stats['mse'] = float(mse)
                stats['nmse'] = float(mse / (np.mean(c1**2) + 1e-10))
            channel_stats.append(stats)
            
    return channel_stats
