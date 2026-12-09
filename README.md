# Monazite Age Clustering

A Python-based workflow for identifying and characterizing monazite age populations. Four age-grouping methods are compared to evaluate their complementary utility in petrochronological investigations.


## Installation & Reproducibility
1. Install [Miniconda](https://www.anaconda.com/docs/getting-started/concepts/anaconda-or-miniconda#miniconda) if Conda is not already installed.
2. Clone the repository...
   - Option 1. Download from this website through ***Code > Download ZIP*** and extract to your machine.
   - Option 2. Install [GitHub Desktop](https://github.com/desktop) and clone the repository.
   - Option 3. Install [Git](https://git-scm.com/install/) and clone from command line.
     ```bash
     git clone https://github.com/masseygeo/monazite-age-clustering.git
     ```
4. Navigate to the repository directory through your terminal...
   ```bash
   cd <YOUR PATH TO monazite-age-clustering>
   ```
5. Create the Conda environment...
   ```bash
   conda env create -f environment.yml
   ```
6. Activate the environment...
   ```bash
   conda activate monazite
   ```
You're now ready to run the notebooks!


## Navigating the Repository
- [`code/`](code)
  - [`01_data_preprocessing.ipynb`](code/01_data_preprocessing.ipynb) - Jupyter notebook for data pre-processing.
  - [`02_cluster_id.ipynb`](code/02_cluster_id.ipynb) - Jupyter notebook for age cluster identification.
  - [`03_cluster_viz.ipynb`](code/03_cluster_viz.ipynb) - Jupyter notebook for age cluster analysis visualization.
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


## Analytical Workflow

### Study Area
The dataset comprises EPMA monazite geochronological and compositional analyses from the Palmer Zone of Transpression in central Massachusetts, New England Appalachians. Analyses are subdivided into five groups based on structural setting, presented from west to east: Mt. Dumplin high strain zone (MDHSZ), Greenwich syncline (GS), Conant Brook shear zone (CBSZ), Central Main zone interior garnet-bearing (CMZI (Grt)) and cordierite-bearing (garnet absent) (CMZI (Crd)) lithologies.

### Data Pre-processing
The original EPMA monazite geochronological and compositional dataset was cleaned and processed for age population analysis. 

- Exclude dates with relative analytical uncertainties exceeding 5%.
- Convert oxide concentrations to elemental weight percentages.
- Add additional features for subdividing analyses.

Check out [`01_data_preprocessing.ipynb`](code/01_data_preprocessing.ipynb) for the complete implementation. 

### Age Cluster Analysis
Age populations are identified through manual grouping and three different clustering methods across the five zones. The geological significance of identified populations were evaluated using textural and compositional characteristics, weighted mean ages, and associated geochronological statistics. Each method provides complementary insights that help distinguish monazite growth events, progressive growth, or potentially unreliable analyses.

Check out [`02_cluster_id.ipynb`](code/02_cluster_id.ipynb) for the age population selection implementations. Then [`03_cluster_viz.ipynb`](code/03_cluster_viz.ipynb) for visualization of the results.

*NOTE: Weighted mean ages and associated statistics follow [Isoplot (Ludwig, 2012)](https://www.bgc.org/isoplot).*


#### Manual Grouping
Age populations are defined manually through integrated evaluation of age probability density distributions, monazite zoning habits, Y concentrations, and weighted mean ages and associated statistics.

Here, manual selection identifies multiple pre-360 Ma populations and younger populations at ca. 350, 340, and 330 Ma with variable age dispersion in the CMZI, CBSZ, and GS. The MDHSZ preserves an older ca. 358 Ma population and three younger, Y-depleted populations.

![Manual grouping results](./results/manual_summary.svg)

- ***Strengths:*** Integrates geological observations directly into population identification.
- ***Limitations:*** Population boundaries may be subjective.

#### K-means Clustering
Dates are partitioned into clusters by minimizing within-cluster sums of squares (WCSS). Cluster numbers (*k*) are selected using the elbow method, supplemented by silhouette scores.

![K-means model selection](./results/kmeans_selection.svg)

K-means reproduces several manually identified populations, including the three younger CBSZ populations. However, several manually identified populations are combined into larger K-means clusters with high age dispersion.

![K-means clustering results](./results/kmeans_summary.svg)

- ***Strength:*** Provides quantitative assessment of manually identified age populations.
- ***Limitation:*** Forces all dates into discrete clusters, potentially combining or subdividing geologically meaningful populations.

#### Gaussian Mixture Modeling (GMM)
Age distributions are modeled as mixtures of Gaussian components. Component numbers (*k*) are selected using BIC minima (MDHSZ, CBSZ, CMZI (Grt)) or constrained by manually identified population counts where BIC selection fails (GS, CMZI (Crd)).

![GMM model selection](./results/gmm_selection.svg)

GMM broadly differentiates older populations of cores from younger populations dominated by overgrowths and rims, but generally presents fewer statistically coherent populations. For example, the three younger CBSZ populations are combined into a highly overdispersed ca. 345 Ma population.

![GMM clustering results](./results/gmm_summary.svg)

- **Strength:** Accommodates overlapping age distributions and provides probabilistic component assignments.
- **Limitation:** Broad Gaussian components may encompass multiple growth populations, and model selection with BIC prefers parsimonious *k* that may not resolve significant growth events.

#### Density-Based Spatial Clustering of Applications with Noise (DBSCAN)
Clusters are identified from local concentrations of dates without prescribing the number of populations. Neighborhood radii (ε) are defined using the dominant mode of analytical age uncertainties (1σ).

![DBSCAN parameter selection](./results/dbscan_selection.svg)

DBSCAN isolates three statistically coherent populations in both the CBSZ and cordierite-bearing CMZI. Conversely, the overdispersed ca. 349 and 301 Ma populations in the garnet-bearing CMZI and MDHSZ, respectively, highlight concentrations of dates potentially associated with protracted or episodic monazite growth.

![DBSCAN clustering results](./results/dbscan_summary.svg)

- **Strength:** Identifies localized concentrations of dates at a temporal scale informed by analytical precision while distinguishing sparsely distributed dates.
- **Limitation:** Population identification is sensitive to neighborhood radius and sampling density.

### Benefits
The integration of conventional geochronological methods with unsupervised machine learning provides several benefits:

- **Quantitative corroboration of age populations:** Evaluates whether geologically defined populations can be reproduced using age as the sole clustering variable.
- **Recognition of complex growth histories:** Differences among clustering methods reveal ambiguities in population boundaries and help distinguish discrete growth episodes from potentially progressive monazite growth.
- **Geological evaluation of statistical populations:** Integrates cluster assignments with compositional and textural characteristics to assess whether statistically identified populations have geological significance.
- **Improved transparency and reproducibility:** Establishes explicit criteria for population identification, model selection, and statistical evaluation, reducing reliance on subjective age grouping.

No individual clustering method consistently resolves all geologically meaningful age populations. Their combined application provides a more comprehensive assessment of the timing and duration of monazite growth.
