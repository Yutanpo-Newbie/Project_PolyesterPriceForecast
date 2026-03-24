import yaml
from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DataLoader
from src.data.preprocessor import TimeSeriesPreprocessor
from src.features.feat_engineering import FeatureEngineering
from src.models.xgboost_model import XGBoostModel
from src.evaluation.metrics import ModelEvaluator

# 日本語フォント設定（オプション）
plt.rcParams['font.sans-serif'] = ['MS Gothic', 'Yu Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_config(config_name: str = "config.yaml") -> dict:
    """設定ファイルを読み込む"""
    config_path = PROJECT_ROOT / "config" / config_name
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config

def run_experiment(config_name: str, experiment_name: str) -> pd.DataFrame:
    """実験を実行して結果を返す"""
    print("\n" + "=" * 80)
    print(f"Experiment: {experiment_name}")
    print(f"Config: {config_name}")
    print("=" * 80)
    
    config = load_config(config_name)
    
    raw_path_from_config = config['data']['raw_data_path']
    if Path(raw_path_from_config).is_absolute():
        data_path = Path(raw_path_from_config)
    else:
        data_path = PROJECT_ROOT / raw_path_from_config
    
    loader = DataLoader(str(data_path))
    df = loader.load_data()
    
    preprocessor = TimeSeriesPreprocessor(
        log_columns=config['features']['log_columns'],
        target_column=config['features']['target_column'].replace('log_', '')
    )
    df_processed = preprocessor.preprocess(df)
    
    feature_eng = FeatureEngineering(
        feature_columns=config['features']['feature_columns'],
        target_column=config['features']['target_column']
    )
    X, y = feature_eng.split_features_target(df_processed)
    
    print(f"Features ({len(X.columns)}): {list(X.columns)}")
    
    model_params = config['model']['xgboost']
    print(f"Model params: n_est={model_params['n_estimators']}, "
          f"lr={model_params['learning_rate']}, depth={model_params['max_depth']}")
    
    evaluator = ModelEvaluator(n_splits=config['evaluation']['n_splits'])
    results = evaluator.cross_validate(
        model_class=XGBoostModel,
        model_params=model_params,
        X=X,
        y=y,
        df_dates=df_processed['Date']
    )
    
    results['experiment'] = experiment_name
    results['config_file'] = config_name
    results['n_features'] = len(X.columns)
    results['n_estimators'] = model_params['n_estimators']
    results['learning_rate'] = model_params['learning_rate']
    results['max_depth'] = model_params['max_depth']
    
    return results

def visualize_results(combined_results: pd.DataFrame):
    """
    実験結果を可視化
    
    5つのグラフを作成:
    1. Fold別RMSE比較
    2. Fold別MAPE比較
    3. 全体性能比較（バーチャート）
    4. 性能のバラつき（ボックスプロット）
    5. 時系列での予測期間の可視化
    """
    
    # フィギュアの準備
    fig = plt.figure(figsize=(20, 12))
    
    # カラーパレット
    colors = sns.color_palette("husl", len(combined_results['experiment'].unique()))
    experiment_colors = dict(zip(combined_results['experiment'].unique(), colors))
    
    # ============================================================
    # 1. Fold別RMSE比較（左上）
    # ============================================================
    ax1 = plt.subplot(2, 3, 1)
    
    for exp_name in combined_results['experiment'].unique():
        exp_data = combined_results[combined_results['experiment'] == exp_name]
        ax1.plot(exp_data['fold'], exp_data['rmse'], 
                marker='o', label=exp_name, linewidth=2,
                color=experiment_colors[exp_name])
    
    ax1.set_xlabel('Fold', fontsize=12)
    ax1.set_ylabel('RMSE', fontsize=12)
    ax1.set_title('RMSE by Fold', fontsize=14, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # ============================================================
    # 2. Fold別MAPE比較（中央上）
    # ============================================================
    ax2 = plt.subplot(2, 3, 2)
    
    for exp_name in combined_results['experiment'].unique():
        exp_data = combined_results[combined_results['experiment'] == exp_name]
        ax2.plot(exp_data['fold'], exp_data['mape'], 
                marker='s', label=exp_name, linewidth=2,
                color=experiment_colors[exp_name])
    
    ax2.set_xlabel('Fold', fontsize=12)
    ax2.set_ylabel('MAPE (%)', fontsize=12)
    ax2.set_title('MAPE by Fold', fontsize=14, fontweight='bold')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # ============================================================
    # 3. 全体性能比較バーチャート（右上）
    # ============================================================
    ax3 = plt.subplot(2, 3, 3)
    
    summary = combined_results.groupby('experiment').agg({
        'rmse': 'mean',
        'mape': 'mean'
    }).reset_index()
    
    x = np.arange(len(summary))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, summary['rmse'], width, 
                    label='RMSE', alpha=0.8, color='steelblue')
    ax3_twin = ax3.twinx()
    bars2 = ax3_twin.bar(x + width/2, summary['mape'], width, 
                         label='MAPE (%)', alpha=0.8, color='coral')
    
    ax3.set_xlabel('Experiment', fontsize=12)
    ax3.set_ylabel('RMSE', fontsize=12, color='steelblue')
    ax3_twin.set_ylabel('MAPE (%)', fontsize=12, color='coral')
    ax3.set_title('Overall Performance Comparison', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels([exp[:20] + '...' if len(exp) > 20 else exp 
                         for exp in summary['experiment']], 
                        rotation=45, ha='right', fontsize=9)
    ax3.tick_params(axis='y', labelcolor='steelblue')
    ax3_twin.tick_params(axis='y', labelcolor='coral')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 凡例
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper left', fontsize=9)
    
    # ============================================================
    # 4. RMSEボックスプロット（左下）
    # ============================================================
    ax4 = plt.subplot(2, 3, 4)
    
    data_for_boxplot = []
    labels_for_boxplot = []
    
    for exp_name in combined_results['experiment'].unique():
        exp_data = combined_results[combined_results['experiment'] == exp_name]
        data_for_boxplot.append(exp_data['rmse'].values)
        labels_for_boxplot.append(exp_name[:20] + '...' if len(exp_name) > 20 else exp_name)
    
    bp = ax4.boxplot(data_for_boxplot, labels=labels_for_boxplot, patch_artist=True)
    
    # 色付け
    for patch, exp_name in zip(bp['boxes'], combined_results['experiment'].unique()):
        patch.set_facecolor(experiment_colors[exp_name])
        patch.set_alpha(0.6)
    
    ax4.set_ylabel('RMSE', fontsize=12)
    ax4.set_title('RMSE Distribution (Stability)', fontsize=14, fontweight='bold')
    ax4.set_xticklabels(labels_for_boxplot, rotation=45, ha='right', fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # ============================================================
    # 5. MAPEボックスプロット（中央下）
    # ============================================================
    ax5 = plt.subplot(2, 3, 5)
    
    data_for_boxplot_mape = []
    
    for exp_name in combined_results['experiment'].unique():
        exp_data = combined_results[combined_results['experiment'] == exp_name]
        data_for_boxplot_mape.append(exp_data['mape'].values)
    
    bp2 = ax5.boxplot(data_for_boxplot_mape, labels=labels_for_boxplot, patch_artist=True)
    
    for patch, exp_name in zip(bp2['boxes'], combined_results['experiment'].unique()):
        patch.set_facecolor(experiment_colors[exp_name])
        patch.set_alpha(0.6)
    
    ax5.set_ylabel('MAPE (%)', fontsize=12)
    ax5.set_title('MAPE Distribution (Stability)', fontsize=14, fontweight='bold')
    ax5.set_xticklabels(labels_for_boxplot, rotation=45, ha='right', fontsize=9)
    ax5.grid(True, alpha=0.3, axis='y')
    
    # ============================================================
    # 6. 検証期間のタイムライン（右下）
    # ============================================================
    ax6 = plt.subplot(2, 3, 6)
    
    # 最初の実験のデータで検証期間を可視化
    first_exp = combined_results['experiment'].unique()[0]
    timeline_data = combined_results[combined_results['experiment'] == first_exp]
    
    for idx, row in timeline_data.iterrows():
        # 訓練期間
        ax6.barh(row['fold'], 
                (row['train_end'] - row['train_start']).days,
                left=row['train_start'],
                height=0.3,
                color='lightblue',
                alpha=0.7,
                label='Train' if idx == timeline_data.index[0] else '')
        
        # 検証期間
        ax6.barh(row['fold'], 
                (row['val_end'] - row['val_start']).days,
                left=row['val_start'],
                height=0.3,
                color='coral',
                alpha=0.7,
                label='Validation' if idx == timeline_data.index[0] else '')
    
    ax6.set_xlabel('Date', fontsize=12)
    ax6.set_ylabel('Fold', fontsize=12)
    ax6.set_title('Time Series Cross-Validation Timeline', fontsize=14, fontweight='bold')
    ax6.legend(loc='best', fontsize=9)
    ax6.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    # 保存
    output_dir = PROJECT_ROOT / "results"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "comparison_visualization.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 Visualization saved to: {output_path}")
    
    plt.show()

def compare_experiments():
    """複数の実験を比較"""
    
    experiments = [
        {
            'config': 'config_base.yaml',
            'name': 'Baseline, 7 features'
        },
        {
            'config': 'config_noDemand_Lag1.yaml',
            'name': 'no Demand and Lag, 4 features'
        },
        {
            'config': 'config_noDemand.yaml',
            'name': 'no Demand,5 features'
        },
        {
            'config': 'config_noLag1.yaml',
            'name': 'noLag, 6 features'
        },
        # {
        #     'config': 'config_tunedParam.yaml',
        #     'name': 'Tuned, 7 features'
        # }
    ]
    
    all_results = []
    
    for exp in experiments:
        try:
            results = run_experiment(exp['config'], exp['name'])
            all_results.append(results)
        except FileNotFoundError as e:
            print(f"\n  Warning: {e}")
            print(f"   Skipping: {exp['name']}")
            continue
    
    if not all_results:
        print("\n No experiments completed!")
        return None
    
    combined_results = pd.concat(all_results, ignore_index=True)
    
    # テキスト出力
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)
    
    summary = combined_results.groupby(['experiment']).agg({
        'rmse': ['mean', 'std'],
        'mape': ['mean', 'std'],
        'n_features': 'first'
    }).round(4)
    
    print(summary)
    
    print("\n" + "=" * 80)
    print("DETAILED COMPARISON")
    print("=" * 80)
    
    for exp_name in combined_results['experiment'].unique():
        exp_data = combined_results[combined_results['experiment'] == exp_name]
        print(f"\n {exp_name}:")
        print(f"   RMSE: {exp_data['rmse'].mean():.4f} ± {exp_data['rmse'].std():.4f}")
        print(f"   MAPE: {exp_data['mape'].mean():.2f}% ± {exp_data['mape'].std():.2f}%")
        print(f"   Features: {exp_data['n_features'].iloc[0]}")
    
    # ベースライン比較
    baseline_data = combined_results[combined_results['experiment'].str.contains('Baseline')]
    
    if not baseline_data.empty:
        baseline_rmse = baseline_data['rmse'].mean()
        baseline_mape = baseline_data['mape'].mean()
        
        print("\n" + "=" * 80)
        print("IMPROVEMENT vs BASELINE")
        print("=" * 80)
        
        for exp_name in combined_results['experiment'].unique():
            if 'Baseline' in exp_name:
                continue
            
            exp_data = combined_results[combined_results['experiment'] == exp_name]
            exp_rmse = exp_data['rmse'].mean()
            exp_mape = exp_data['mape'].mean()
            
            rmse_improvement = ((baseline_rmse - exp_rmse) / baseline_rmse) * 100
            mape_improvement = ((baseline_mape - exp_mape) / baseline_mape) * 100
            
            print(f"\n{exp_name}:")
            if rmse_improvement > 0:
                print(f"  RMSE: ✓ IMPROVED by {rmse_improvement:.2f}%")
            else:
                print(f"  RMSE: ✗ DEGRADED by {abs(rmse_improvement):.2f}%")
            
            if mape_improvement > 0:
                print(f"  MAPE: ✓ IMPROVED by {mape_improvement:.2f}%")
            else:
                print(f"  MAPE: ✗ DEGRADED by {abs(mape_improvement):.2f}%")
    
    # CSV保存
    output_path = PROJECT_ROOT / "results" / "feature_comparison.csv"
    output_path.parent.mkdir(exist_ok=True)
    combined_results.to_csv(output_path, index=False)
    print(f"\n📊 Results saved to: {output_path}")
    
    # 可視化
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS...")
    print("=" * 80)
    visualize_results(combined_results)
    
    return combined_results

if __name__ == "__main__":
    compare_experiments()