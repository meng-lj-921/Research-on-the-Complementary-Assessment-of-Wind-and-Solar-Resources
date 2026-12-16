import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


class RadiationDataChecker:
    def __init__(self, prediction_path):
        """
        Initialize radiation data checker

        Parameters:
        prediction_path: str, path to prediction results folder
        """
        self.prediction_path = prediction_path

        # Model files
        self.models = {
            'NODE-SA-ConvLSTM': 'node_sa_convlstm_predictions_denorm_20250704_202438.npy',
            'BiLSTM': 'bilstm_predictions_denorm_20250709_211428.npy',
            'CNN-GRU-LSTM': 'cnn_gru_lstm_pred_den_20250709_195758.npy',
            'Ultra Fast Mamba': 'ultra_fast_mamba_predictions_denorm_20250710_194911.npy',
            'COA-CNN-LSTM': 'coa_cnn_lstm_predictions_denorm_20250709_180241.npy'
        }

        # Target and mask files
        self.target_file = 'node_sa_convlstm_targets_denorm_20250704_202438.npy'
        self.mask_file = 'node_sa_convlstm_masks_20250704_202438.npy'

        # Variable information
        self.variables = {
            2: {'name': 'ssrd', 'desc': 'Solar Radiation', 'unit': 'J/m²'},
            3: {'name': 'fdir', 'desc': 'Direct Radiation', 'unit': 'J/m²'}
        }

        self.load_data()

    def load_data(self):
        """Load all model prediction data"""
        print("🔄 Loading radiation data...")

        self.model_data = {}

        # Load model predictions
        for model_name, filename in self.models.items():
            try:
                filepath = f"{self.prediction_path}/{filename}"
                data = np.load(filepath)
                self.model_data[model_name] = data
                print(f"✅ {model_name}: {data.shape}")
            except Exception as e:
                print(f"❌ {model_name}: {e}")

        # Load target data
        try:
            target_path = f"{self.prediction_path}/{self.target_file}"
            self.target_data = np.load(target_path)
            print(f"✅ Target data: {self.target_data.shape}")
        except Exception as e:
            print(f"❌ Target data: {e}")

        # Load mask data
        try:
            mask_path = f"{self.prediction_path}/{self.mask_file}"
            self.mask_data = np.load(mask_path)
            print(f"✅ Mask data: {self.mask_data.shape}")
        except Exception as e:
            print(f"❌ Mask data: {e}")
            self.mask_data = None

    def check_radiation_ranges(self, time_idx=100, show_details=True):
        """
        Check radiation data ranges for all models

        Parameters:
        time_idx: int, time step to check
        show_details: bool, whether to show detailed statistics
        """
        print(f"\n🔍 RADIATION DATA RANGE CHECK - Time Step: {time_idx}")
        print("=" * 80)

        # Check both ssrd and fdir
        for var_idx in [2, 3]:  # ssrd=2, fdir=3
            var_info = self.variables[var_idx]
            print(f"\n📊 {var_info['desc']} ({var_info['name']}) - Variable Index: {var_idx}")
            print("-" * 60)

            # Collect all data for comparison
            all_model_data = {}

            # Check each model
            for model_name in self.models.keys():
                if model_name in self.model_data:
                    data = self.model_data[model_name][time_idx, var_idx, :, :]
                    all_model_data[model_name] = data

                    print(f"\n{model_name}:")
                    print(f"  Shape: {data.shape}")
                    print(f"  Range: [{data.min():.6f}, {data.max():.6f}]")
                    print(f"  Mean: {data.mean():.6f}")
                    print(f"  Std: {data.std():.6f}")

                    # Check if all values are the same
                    unique_vals = np.unique(data)
                    if len(unique_vals) == 1:
                        print(f"  ⚠️  WARNING: All values are identical = {unique_vals[0]:.6f}")
                    elif len(unique_vals) < 10:
                        print(f"  ⚠️  WARNING: Only {len(unique_vals)} unique values: {unique_vals}")
                    else:
                        print(f"  ✅ Normal: {len(unique_vals)} unique values")

                    # Check for extreme values
                    if data.min() < -1000 or data.max() > 10000:
                        print(f"  ⚠️  WARNING: Extreme values detected!")

                    if show_details:
                        # Show distribution
                        percentiles = np.percentile(data, [0, 1, 5, 25, 50, 75, 95, 99, 100])
                        print(f"  Percentiles: {percentiles}")

            # Check target data
            target_data = self.target_data[time_idx, var_idx, :, :]
            all_model_data['ERA5 (Ground Truth)'] = target_data

            print(f"\nERA5 (Ground Truth):")
            print(f"  Shape: {target_data.shape}")
            print(f"  Range: [{target_data.min():.6f}, {target_data.max():.6f}]")
            print(f"  Mean: {target_data.mean():.6f}")
            print(f"  Std: {target_data.std():.6f}")

            unique_vals = np.unique(target_data)
            if len(unique_vals) < 10:
                print(f"  ⚠️  WARNING: Only {len(unique_vals)} unique values: {unique_vals}")
            else:
                print(f"  ✅ Normal: {len(unique_vals)} unique values")

            if show_details:
                percentiles = np.percentile(target_data, [0, 1, 5, 25, 50, 75, 95, 99, 100])
                print(f"  Percentiles: {percentiles}")

            # Summary comparison
            print(f"\n📋 SUMMARY for {var_info['name']}:")
            print(f"{'Model':<20} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Status'}")
            print("-" * 80)

            for name, data in all_model_data.items():
                unique_count = len(np.unique(data))
                status = "✅ Normal" if unique_count > 10 else f"⚠️  {unique_count} unique"
                print(
                    f"{name:<20} {data.min():<12.3f} {data.max():<12.3f} {data.mean():<12.3f} {data.std():<12.3f} {status}")

            print("=" * 80)

    def check_mask_effect(self, time_idx=100):
        """Check how mask affects radiation data"""
        print(f"\n🎭 MASK EFFECT CHECK - Time Step: {time_idx}")
        print("=" * 80)

        if self.mask_data is None:
            print("❌ No mask data available")
            return

        mask = self.mask_data[time_idx, :, :]
        print(f"Mask shape: {mask.shape}")
        print(f"Mask range: [{mask.min():.3f}, {mask.max():.3f}]")
        print(f"Mask unique values: {np.unique(mask)}")

        for var_idx in [2, 3]:  # ssrd=2, fdir=3
            var_info = self.variables[var_idx]
            print(f"\n📊 {var_info['desc']} MASK EFFECT:")
            print("-" * 50)

            # Check target data with different mask thresholds
            target_data = self.target_data[time_idx, var_idx, :, :]

            for threshold in [0, 0.1, 0.5, 1.0]:
                masked_data = np.where(mask >= threshold, target_data, np.nan)
                valid_count = np.sum(~np.isnan(masked_data))

                if valid_count > 0:
                    print(
                        f"  Mask ≥{threshold}: {valid_count:>3} valid points, range=[{np.nanmin(masked_data):.6f}, {np.nanmax(masked_data):.6f}]")
                else:
                    print(f"  Mask ≥{threshold}: {valid_count:>3} valid points")

            # Check main model with mask
            if 'NODE-SA-ConvLSTM' in self.model_data:
                main_data = self.model_data['NODE-SA-ConvLSTM'][time_idx, var_idx, :, :]
                print(f"\n  NODE-SA-ConvLSTM with different masks:")
                for threshold in [0, 0.1, 0.5, 1.0]:
                    masked_data = np.where(mask >= threshold, main_data, np.nan)
                    valid_count = np.sum(~np.isnan(masked_data))

                    if valid_count > 0:
                        print(
                            f"    Mask ≥{threshold}: {valid_count:>3} valid points, range=[{np.nanmin(masked_data):.6f}, {np.nanmax(masked_data):.6f}]")
                    else:
                        print(f"    Mask ≥{threshold}: {valid_count:>3} valid points")

    def create_comparison_plot(self, time_idx=100, save_path=None):
        """Create comparison plot for radiation data ranges"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        for i, var_idx in enumerate([2, 3]):  # ssrd=2, fdir=3
            var_info = self.variables[var_idx]

            # Plot 1: All models range comparison
            ax1 = axes[i, 0]
            model_names = list(self.models.keys()) + ['ERA5 (Ground Truth)']
            mins, maxs, means = [], [], []

            for model_name in model_names:
                if model_name == 'ERA5 (Ground Truth)':
                    data = self.target_data[time_idx, var_idx, :, :]
                else:
                    data = self.model_data[model_name][time_idx, var_idx, :, :]

                mins.append(data.min())
                maxs.append(data.max())
                means.append(data.mean())

            x = range(len(model_names))
            ax1.bar(x, maxs, alpha=0.7, label='Max', color='red')
            ax1.bar(x, mins, alpha=0.7, label='Min', color='blue')
            ax1.scatter(x, means, color='black', s=50, label='Mean', zorder=5)

            ax1.set_title(f'{var_info["desc"]} - Value Ranges')
            ax1.set_ylabel(f'{var_info["unit"]}')
            ax1.set_xticks(x)
            ax1.set_xticklabels(model_names, rotation=45, ha='right')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # Plot 2: Distribution histogram
            ax2 = axes[i, 1]

            for model_name in model_names:
                if model_name == 'ERA5 (Ground Truth)':
                    data = self.target_data[time_idx, var_idx, :, :]
                    color = 'red'
                    alpha = 0.7
                else:
                    data = self.model_data[model_name][time_idx, var_idx, :, :]
                    color = None
                    alpha = 0.5

                ax2.hist(data.flatten(), bins=50, alpha=alpha, label=model_name,
                         density=True, color=color)

            ax2.set_title(f'{var_info["desc"]} - Distribution')
            ax2.set_xlabel(f'{var_info["unit"]}')
            ax2.set_ylabel('Density')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Comparison plot saved: {save_path}")

        plt.show()

    def full_check(self, time_idx=100, save_plot=True):
        """Perform full radiation data check"""
        print("🚀 STARTING FULL RADIATION DATA CHECK")
        print("=" * 80)

        # Basic range check
        self.check_radiation_ranges(time_idx, show_details=True)

        # Mask effect check
        self.check_mask_effect(time_idx)

        # Create comparison plot
        if save_plot:
            save_path = f"radiation_data_analysis_timestep{time_idx}.png"
            self.create_comparison_plot(time_idx, save_path)

        print("\n🎉 RADIATION DATA CHECK COMPLETED!")
        print("=" * 80)


# Usage example
if __name__ == "__main__":
    # Set prediction path
    prediction_path = r"D:\wdq\project1\prediction_results"

    # Create checker
    checker = RadiationDataChecker(prediction_path)

    # Run full check
    checker.full_check(time_idx=100, save_plot=True)

    # You can also run individual checks:
    # checker.check_radiation_ranges(time_idx=100)
    # checker.check_mask_effect(time_idx=100)
    # checker.create_comparison_plot(time_idx=100)