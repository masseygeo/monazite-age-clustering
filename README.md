# Monazite Age Clustering

A Python-based workflow for identifying and characterizing monazite age populations. Four age-grouping methods are compared to evaluate their complementary utility in petrochronological investigations.


# Installation & Reproducibility
1. Install [Miniconda](https://docs.anaconda.com/miniconda/) if Conda is not already installed.
2. Clone the repository.
3. Access the repository directory through your terminal:
   ```bash
   cd monazite-age-clustering
   ```
4. Create the Conda environment:
   ```bash
   conda env create -f environment.yml
   ```
5. Activate the environment:
   ```bash
   conda activate monazite
   ```
You're now ready to run the notebooks!


# Navigating the Repository
- [`code/`](code)
  - [`01_data_preprocessing.ipynb`](code/01_data_preprocessing.ipynb) - Jupyter notebook for data pre-processing.
  - [`02_cluster_id.ipynb`](code/02_cluster_id.ipynb) - Jupyter notebook for age cluster identification.
  - [`03_cluster_viz.ipynb`](code/03_cluster_viz.ipynb) - Jupyter notebook for age cluster analysis visualization.
  - [`eda.ipynb`](code/eda.ipynb) - Jupyter notebook for exploratory data analysis.
  - [`clustering.py`](code/clustering.py) - Python functions for cluster identification and labeling.
  - [`geochronology.py`](code/geochronology.py) - Python functions for [Isoplot](https://www.bgc.org/isoplot) weighted mean and statistical calculations.
  - [`plotting.py`](code/plotting.py) - Python functions for model selection and summary figures.
  - [`utils.py`](code/utils.py) - Python functions for implementation utilities and global variables.

- [`data/`](data)
   - [`mnz_compiled.csv`](data/mnz_compiled.csv) - Original dataset.
   - [`mnz_cleaned.csv`](data/mnz_cleaned.csv) - Cleaned dataset used for analysis.

- [`results/`](results)
   - `*_ages.csv` - Weighted mean ages and statistics for age groups identified with each method.
   - `*_labels.csv` - Age group assignments of each method.
   - `*_selection.svg` - Manually selected group boundaries and model selection criteria.
   - `*_summary.svg` - Geochronology, monazite, and age group statistics for each method. 
   - [`gmm_components.csv`](results/gmm_components.csv) - Identified Gaussian component statistics.

- [`environment.yml`](environment.yml) - Reproducible environment specification.


# Analytical Workflow

## Data Pre-processing
The original EPMA monazite geochronological and compositional dataset is cleaned and processed for age population analysis. 

- Exclude dates with relative analytical uncertainties exceeding 5%.
- Convert oxide concentrations to elemental weight percentages.
- Add additional features for subdividing analyses.

Check out [`01_data_preprocessing.ipynb`](code/01_data_preprocessing.ipynb) for the complete implementation. 

## Age Cluster Analysis

Age populations are identified through manual grouping and three complementary clustering methods across five analysis zones within the Palmer Zone of Transpression in the New England Appalachians. The geological significance of identified populations is evaluated using textural and compositional characteristics, weighted mean ages, and associated geochronological statistics. Each method provides complementary insights that help distinguish discrete monazite growth events, protracted or episodic growth, and potentially unreliable analyses.

Check out [`02_cluster_id.ipynb`](code/02_cluster_id.ipynb) for the age population selection implementations.

[`03_cluster_viz.ipynb`](code/03_cluster_viz.ipynb) for visualization of the results.

*NOTE: Weighted mean ages and associated statistics follow [Isoplot (Ludwig, 2012)](https://www.bgc.org/isoplot).*


### Manual Grouping
Age populations are defined manually through integrated evaluation of age probability density distributions, monazite zoning habits, Y concentrations, and weighted mean ages and associated statistics.

![Manual grouping results](./results/manual_summary.svg)

- **Strength:** Integrates geological observations directly into population identification.
- **Limitation:** Population boundaries may be subjective, particularly where age distributions overlap or lack distinct features.

### K-means Clustering

Dates are partitioned into clusters by minimizing within-cluster sums of squares (WCSS). Cluster numbers (*k*) are selected using the elbow method, supplemented by silhouette scores.

![K-means model selection](./results/kmeans_selection.svg)

Identified age populations are presented alongside aggregated zoning characteristics, Y concentrations, and age statistics to evaluate their geological significance.

![K-means clustering results](./results/kmeans_summary.svg)

- **Strength:** Provides quantitative assessment of manually identified age populations and their boundaries.
- **Limitation:** Forces all dates into discrete clusters, potentially combining or subdividing geologically meaningful populations.

### Gaussian Mixture Modeling (GMM)

Age distributions are modeled as mixtures of Gaussian components. Component numbers (*k*) are selected using BIC minima or constrained by manually identified population counts where BIC selection fails.

![GMM model selection](./results/gmm_selection.svg)

Identified age populations are presented alongside aggregated zoning characteristics, Y concentrations, and age statistics to evaluate their geological significance.

![GMM clustering results](./results/gmm_summary.svg)

- **Strength:** Accommodates overlapping age distributions and provides probabilistic component assignments.
- **Limitation:** Broad Gaussian components may encompass multiple growth populations, model selection may not be completely data-driven and require geological constraints, and model selection with BIC prefers parsimonious *k* that may not resolve significant growth events.

### Density-Based Spatial Clustering of Applications with Noise (DBSCAN)

Clusters are identified from local concentrations of dates without prescribing the number of populations. Neighborhood radii (ε) are defined using the dominant mode of analytical age uncertainties (1σ).

![DBSCAN parameter selection](./results/dbscan_selection.svg)

Identified age populations are presented alongside aggregated zoning characteristics, Y concentrations, and age statistics to evaluate their geological significance.


![DBSCAN clustering results](./results/dbscan_summary.svg)

- **Strength:** Identifies localized concentrations of dates at a temporal scale informed by analytical precision while distinguishing sparsely distributed dates.
- **Limitation:** Population identification is sensitive to neighborhood radius and sampling density.

## Methodological Contributions

The integration of conventional geochronological methods with unsupervised machine learning provides several benefits:

- **Quantitative corroboration of age populations:** Evaluates whether geologically defined populations can be reproduced using age as the sole clustering variable.
- **Recognition of complex growth histories:** Differences among clustering methods reveal ambiguities in population boundaries and help distinguish discrete growth episodes from potentially protracted or episodic monazite growth.
- **Geological evaluation of statistical populations:** Integrates cluster assignments with compositional and textural characteristics to assess whether statistically identified populations have geological significance.
- **Improved transparency and reproducibility:** Establishes explicit criteria for population identification, model selection, and statistical evaluation, reducing reliance on subjective age grouping.

No individual clustering method consistently resolves all geologically meaningful age populations. Their combined application provides a more comprehensive assessment of the timing and duration of monazite growth.
