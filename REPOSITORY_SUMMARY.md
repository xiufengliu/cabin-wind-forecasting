# Cabin Wind Power Forecasting - Repository Summary

This document provides a comprehensive overview of the standalone Cabin repository structure and contents.

## Repository Structure

```
cabin-wind-forecasting/
├── cabin/                          # Main package
│   ├── __init__.py                 # Package initialization and exports
│   ├── cli.py                      # Command-line interface
│   ├── models/                     # Model implementations
│   │   ├── __init__.py            # Models module initialization
│   │   ├── base.py                # Base components (GAR, KAN, activations)
│   │   ├── components.py          # ARM and CAV modules
│   │   └── cabin.py               # Main Cabin model
│   └── utils/                      # Utility functions
│       ├── __init__.py            # Utils module initialization
│       ├── preprocessing.py       # Data preprocessing utilities
│       └── metrics.py             # Evaluation metrics and tools
├── examples/                       # Example scripts
│   ├── __init__.py                # Examples module initialization
│   ├── basic_usage.py             # Simple usage demonstration
│   ├── training_example.py        # Complete training pipeline
│   ├── evaluation_example.py      # Model evaluation and analysis
│   ├── data_preparation.py        # Data preprocessing examples
│   └── paper_reproduction.py      # Paper results reproduction
├── tests/                          # Unit tests
│   ├── __init__.py                # Tests module initialization
│   ├── test_cabin_model.py        # Tests for main Cabin model
│   ├── test_base_components.py    # Tests for base components
│   └── test_utils.py              # Tests for utility functions
├── README.md                       # Main documentation
├── setup.py                       # Package installation configuration
├── requirements.txt               # Package dependencies
├── LICENSE                        # MIT license
├── CONTRIBUTING.md                # Contribution guidelines
├── CHANGELOG.md                   # Version history and changes
├── validate_installation.py       # Installation validation script
└── REPOSITORY_SUMMARY.md          # This file
```

## Core Components

### 1. Main Cabin Model (`cabin/models/cabin.py`)
- **Three Architecture Variants**:
  - `only_target`: Uses only historical wind power data
  - `data_first`: Early fusion of power and ambient data
  - `learning_first`: Separate feature learning then fusion
- **Configurable ARM Modules**: Sample, temporal, and feature-wise softmax
- **Adaptive to Data Availability**: Handles missing ambient variables gracefully

### 2. Base Components (`cabin/models/base.py`)
- **GAR (Global Autoregression)**: Temporal modeling component
- **KAN (Kolmogorov-Arnold Networks)**: Advanced non-linear function approximation
- **KANLinear**: Individual KAN layer with B-spline basis functions
- **Activation Functions**: Comprehensive activation utilities including custom Sin

### 3. Model Components (`cabin/models/components.py`)
- **AmbientRepresentationModule (ARM)**: Multi-dimensional feature extraction
- **CollaborationAmbientVariables (CAV)**: Feature integration using GAR and KAN

### 4. Utilities (`cabin/utils/`)
- **Preprocessing** (`preprocessing.py`):
  - Data normalization and denormalization
  - Sliding window creation
  - Dataset classes and data loaders
  - Sample data generation
- **Metrics** (`metrics.py`):
  - Comprehensive evaluation metrics (MSE, MAE, RMSE, CV-RMSE, R², MAPE, NRMSE)
  - Model evaluation pipeline
  - Early stopping utility
  - Visualization helpers

## Key Features

### Model Capabilities
- **Multi-variate Forecasting**: Support for multiple turbines and ambient variables
- **Flexible Architecture**: Three distinct modes for different data scenarios
- **Advanced Components**: ARM with configurable softmax, KAN for non-linear modeling
- **GPU Support**: CUDA acceleration for training and inference
- **Batch Processing**: Efficient batch-wise operations

### Data Handling
- **Multiple Formats**: NumPy arrays, pandas DataFrames, CSV files
- **Quality Checks**: Missing data detection, outlier identification
- **Preprocessing Pipeline**: Normalization, window creation, train/val/test splits
- **Synthetic Data**: Built-in synthetic data generation for testing

### Evaluation and Analysis
- **Comprehensive Metrics**: Industry-standard forecasting metrics
- **Model Comparison**: Tools for comparing multiple models
- **Visualization**: Prediction plots, residual analysis, performance charts
- **Statistical Analysis**: Correlation analysis, data distribution checks

## Examples and Documentation

### Example Scripts
1. **basic_usage.py**: Simple model initialization and prediction
2. **training_example.py**: Complete training pipeline with early stopping
3. **evaluation_example.py**: Comprehensive model evaluation and analysis
4. **data_preparation.py**: Data loading, preprocessing, and quality checks
5. **paper_reproduction.py**: Comparison with baseline models

### Documentation
- **README.md**: Comprehensive usage guide with installation and examples
- **CONTRIBUTING.md**: Development guidelines and contribution process
- **CHANGELOG.md**: Version history and feature documentation
- **API Documentation**: Detailed docstrings for all public functions

## Testing and Validation

### Unit Tests
- **test_cabin_model.py**: Tests for main Cabin model functionality
- **test_base_components.py**: Tests for GAR, KAN, and activation functions
- **test_utils.py**: Tests for preprocessing and metrics utilities

### Validation Script
- **validate_installation.py**: Comprehensive installation validation
- Tests all major functionality
- Provides clear pass/fail results
- Includes error diagnostics

## Installation and Usage

### Installation Methods
1. **From Source**: `pip install -e .`
2. **From PyPI**: `pip install cabin-wind-forecasting` (when published)
3. **Development**: `pip install -e ".[dev]"` for development dependencies

### Quick Start
```python
from cabin import Cabin
from cabin.utils import load_sample_data, prepare_data

# Load sample data
power_data, ambient_data = load_sample_data("synthetic")

# Initialize model
model = Cabin(
    input_window_size=10,
    input_vars=1,
    output_window_size=1,
    output_vars=1,
    ex_vars=4,
    mode='data_first'
)

# Make predictions
predictions = model(power_tensor, ambient_tensor)
```

## Research Foundation

Based on the paper:
**"Cabin: A Collaborative and Adaptive Framework for Wind Power Forecasting Integrating Ambient Variables"**

- **Authors**: Senzhen Wu, Yu Chen, Xinhao He, Zhijin Wang, Xiufeng Liu, Yonggang Fu
- **Performance**: Up to 48.63% MSE reduction, 28.33% CV-RMSE reduction vs baselines
- **Evaluation**: Tested against 34 baseline models on TWPF and GWPF datasets

## Technical Specifications

### Requirements
- Python 3.8+
- PyTorch 1.9+
- NumPy 1.21+
- pandas 1.3+
- scikit-learn 1.0+

### Compatibility
- **Platforms**: Windows, macOS, Linux
- **Python Versions**: 3.8, 3.9, 3.10, 3.11
- **PyTorch Versions**: 1.9+ and 2.0+

### Performance
- **Memory Efficient**: Optimized tensor operations
- **Scalable**: From small experiments to large deployments
- **Fast Training**: GPU acceleration support

## Future Development

### Planned Features (v1.1.0+)
- Additional ARM variants
- More KAN configurations
- Hyperparameter optimization
- Model interpretability tools
- Multi-site forecasting
- Probabilistic forecasting
- Online learning support

### Contributing
- See CONTRIBUTING.md for development guidelines
- All contributions welcome: bug fixes, features, documentation
- Comprehensive test coverage required
- Code style: Black formatting, type hints, docstrings

## License and Citation

### License
MIT License - see LICENSE file for details

### Citation
```bibtex
@article{wu2024cabin,
  title={Cabin: A Collaborative and Adaptive Framework for Wind Power Forecasting Integrating Ambient Variables},
  author={Wu, Senzhen and Chen, Yu and He, Xinhao and Wang, Zhijin and Liu, Xiufeng and Fu, Yonggang},
  journal={Energy},
  year={2024}
}
```

## Support and Contact

- **Issues**: GitHub Issues for bug reports and feature requests
- **Discussions**: GitHub Discussions for questions and ideas
- **Email**: szwbyte@gmail.com for direct contact
- **Documentation**: README.md and example scripts

---

This repository provides a complete, standalone implementation of the Cabin wind power forecasting framework, ready for research, development, and production use.
