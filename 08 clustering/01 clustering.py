# import sys; sys.path.insert(0, "08 clustering/")

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
import statsmodels.api as sm
from mlfeatures import Recipe, RecipeTransformer, StepDrop, StepNormalize
from mlfeatures import Selectors as s
from pandas import crosstab
from plotnine import *
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from sklearn.model_selection import GridSearchCV, RepeatedKFold
from sklearn.pipeline import Pipeline

# Learn more at:
# https://scikit-learn.org/stable/modules/clustering.html

# The Data ---------------------------------------

# Violent Crime Rates by US State in 1973
USArrests = pl.from_pandas(
    sm.datasets.get_rdataset("USArrests", "datasets").data,
    include_index=True,  # the states are the row names
).rename({"rownames": "state"})
display(USArrests)

variables = ["Murder", "Assault", "UrbanPop", "Rape"]

sns.pairplot(USArrests.select(variables).to_pandas())
plt.show()
# there are some associations between variables, but are there CLUSTERS?

# Note: no need to split into train/test sets for clustering, since we are not
# trying to predict anything. We will be using all the data to find clusters,
# and then we will validate the clusters using internal and external validation
# methods.

## Preprocessing -------------------

display(USArrests.select(variables).describe())
# variables are on very different scales.
# We should re-scale them.

recipe = (
    Recipe()
    # (the state names are not used in the clustering)
    .add(StepDrop("state"))
    .add(StepNormalize(s.numeric_features()))
)

# We will make a copy of the processed data:
USArrests_z = recipe.fit(USArrests).transform(USArrests)

## t-SNE plot -------------------------------------------------

# t-SNE plots are useful for visualizing high dimensional data in 2D space.
# Unlike PCA or other methods we've discussed, t-SNE is *only* good for
# visualization - it is a non-linear method the preserve the local structure of
# data but not the global structure of the data.
# Read more:
# https://biostatsquid.com/pca-umap-tsne-comparison/
# https://pair-code.github.io/understanding-umap/

# It is also non-deterministic = it will return different results each time,
# so don't forget to set a seed (random_state):
tsne = TSNE(n_components=2, perplexity=5, random_state=4419)
# Default perplexity is 30, but this value is too large for our small dataset.

tsne_xy = tsne.fit_transform(USArrests_z)

USArrests_tSNE = pl.DataFrame(
    {
        "tsne1": tsne_xy[:, 0],
        "tsne2": tsne_xy[:, 1],
        "state": USArrests["state"],
    }
)


# Let's make a little plotting helper:
def plot_tsne(series=None):
    plot_data = USArrests_tSNE
    point_mapping = aes()

    if series is not None:
        plot_data = USArrests_tSNE.with_columns(series)
        point_mapping = aes(color=series.name)

    return (
        ggplot(plot_data, aes("tsne1", "tsne2"))
        + geom_point(point_mapping, size=2, show_legend=False)
        + geom_text(
            aes(label="state"),
            size=6,
            nudge_y=0.8,
            adjust_text={"expand_points": (1.5, 1.5)},
        )
        # scales are meaningless, so remove them
        + theme_void()
    )


plot_tsne().show()
# It seems like there are 3 or 4 clumps of high-D (4D in our case) data.


# Partitioning Clustering --------------------------------------------------------

# Partitioning clustering tries to classify observations into mutually exclusive
# clusters, such that observations within the same cluster are as similar as
# possible (i.e., high intra-class similarity), whereas observations from
# different clusters are as dissimilar as possible (i.e., low inter-class
# similarity)

# We will be using k-means clustering, which is a popular partitioning
# clustering method.
km_spec = KMeans(
    n_clusters=4,  # we will... tune this?
    n_init=20,  # how many random starting centers
    random_state=4419,
)
# NOTE: If n_init > 1, then K-means clustering will be performed using multiple
# random assignments in Step 1 of the Algorithm, and KMeans will report only
# the best results.
# It is recommended always running K-means clustering with a large start, such
# as 20 or 50, since otherwise an undesirable local optimum may be obtained.


# The preprocessing and the clustering go into a single pipeline:
km_pipe = Pipeline(
    [
        ("preprocessor", RecipeTransformer(recipe)),
        ("kmeans", km_spec),
    ]
)


## Tuning the number of clusters -----------------
# https://www.datanovia.com/en/lessons/determining-the-optimal-number-of-clusters-3-must-know-methods/

# Unlike supervised learning, there is no "ground truth" to compare our clusters
# to. Instead, we can use methods that evaluate the quality of the clustering
# based on the data itself.

from utils import silhouette_oos_score, sse_within_oos_score

km_tuner = GridSearchCV(
    km_pipe,
    param_grid={"kmeans__n_clusters": range(1, 11)},
    cv=RepeatedKFold(n_splits=5, n_repeats=5, random_state=4419),
    scoring={
        "sse_within": sse_within_oos_score,
        "silhouette": silhouette_oos_score,
    },
    refit=False,  # there is no "best" model to select - we look at the metrics
)
km_tuner.fit(USArrests)

tuning_results = (
    pl.DataFrame(km_tuner.cv_results_)
    .select(
        pl.col("param_kmeans__n_clusters").alias("num_clusters"),
        "mean_test_sse_within",
        "mean_test_silhouette",
    )
    .rename(lambda col: col.removeprefix("mean_test_"))
)

## Elbow method: drop in within-cluster variance:
(
    ggplot(tuning_results, aes("num_clusters", "sse_within"))
    + geom_line()
    + geom_point()
    + scale_x_continuous(breaks=range(1, 11))
).show()
# Note that, the elbow method is sometimes ambiguous (like here).

## Average silhouette method: Measures the quality of a clustering - how well
# each object lies within its cluster. A high average silhouette width indicates
# a good clustering.
(
    ggplot(
        tuning_results.drop_nulls("silhouette"),
        aes("num_clusters", "silhouette"),
    )
    + geom_line()
    + geom_point()
    + scale_x_continuous(breaks=range(1, 11))
).show()

# Let's go with 4 clusters, which seems to be a reasonable choice here
km_pipe.set_params(kmeans__n_clusters=4).fit(USArrests)


## Examining the results  -----------------

# the clusters' centers (on the preprocessed data)
km_centroids = pl.DataFrame(
    km_pipe["kmeans"].cluster_centers_, schema=variables
).with_row_index("cluster")
display(km_centroids)
# We can now label the clusters based on these centers.
km_labels = ["High Rural", "Low Rural", "Low Urban", "High Urban"]
# ... and extract the assignment of observations to each cluster:
km_cluster = pl.Series(
    "km_cluster", [km_labels[c] for c in km_pipe["kmeans"].labels_]
)

# Number of observations in each cluster
display(km_cluster.value_counts())

# Add the cluster labels to the original data:
USArrests = USArrests.with_columns(km_cluster)

# We can also find the centers on the original scale:
display(
    USArrests.group_by("km_cluster")
    .agg(pl.col(variables).mean())
    .sort("km_cluster")
)


# Plotting each observation colored according to its cluster assignment:
sns.pairplot(
    USArrests.select(variables + ["km_cluster"]).to_pandas(), hue="km_cluster"
)
plt.show()

# How does this look on our t-SNE plot?
plot_tsne(USArrests["km_cluster"]).show()


## More partitioning methods ---------------------------

# scikit-learn-extra provides several other clustering algorithms such as
# KMedoids and CLARA. See:
# https://scikit-learn-extra.readthedocs.io/en/stable/api.html#clustering


# Hierarchical Clustering ---------------------------------------------------------

# Unlike k-means, we don't need to decide on the number of clusters in advance.
# We do however need to decide on:
# 1. A dissimilarity metric
# 2. A linkage method

# There are several dissimilarity metrics to choose from...
help(pdist)

# There is also a proximity-based approach using random forests, which you can
# implement in Python with some effort. See:
# https://gradientdescending.com/unsupervised-random-forest-example/


# We also have serval linkage methods to choose from:
help(linkage)

# We will use the Euclidean distance (which is the default) with complete
# linkage, but you should feel free to experiment with other dissimilarity
# metrics / linkages and see how they affect your results.
d_euc = pdist(USArrests_z, metric="euclidean")
hc_complete = linkage(d_euc, method="complete")


## Exploring the dendrogram ---------------------------
# _Now_ we can plot the dendrogram (with small-ish samples) and decide on the
# number of clusters.

dendrogram(hc_complete, labels=USArrests["state"])
plt.show()
# The labels at the bottom of the plot identify each observation.

# We can also add a line to see where a cut would fall (h = 2):
dendrogram(
    hc_complete,
    labels=USArrests["state"].to_list(),
    leaf_rotation=90,
    color_threshold=2,
)
plt.axhline(y=2, color="red", linestyle="--")
plt.show()


## Cut the tree and examine the results  -----------------

# Determining the cluster labels for each observation is done by cutting the
# dendrogram, either at a specific height (criterion="distance") or by
# specifying the number of clusters (criterion="maxclust").
hc_cut_k4 = fcluster(hc_complete, t=4, criterion="maxclust")
hc_cut_h2 = fcluster(hc_complete, t=2, criterion="distance")

# We can also get the cluster centers (on the preprocessed or raw data) - after
# cutting the tree:
display(
    USArrests_z.with_columns(hc_cluster=pl.Series(hc_cut_k4))
    .group_by("hc_cluster")
    .agg(pl.all().mean())
    .sort("hc_cluster")
)


# Name the clusters:
hc_labels = ["Low Rural", "Low Urban", "High Urban", "High Rural"]
hc_cluster = pl.Series("hc_cluster", [hc_labels[c - 1] for c in hc_cut_k4])

# Add the cluster labels to the original data:
USArrests = USArrests.with_columns(hc_cluster)

# Plotting each observation colored according to its cluster assignment:
sns.pairplot(
    USArrests.select(variables + ["hc_cluster"]).to_pandas(),
    hue="hc_cluster",
)
plt.show()

# How does this look on our t-SNE plot?
plot_tsne(hc_cluster).show()

# Do the methods agree?
display(
    crosstab(
        hc_cluster,
        km_cluster,
        rownames=[hc_cluster.name],
        colnames=[km_cluster.name],
    )
)

# See also scipy.optimize.linear_sum_assignment for reconciling clusters across
# methods.


# Model based clustering -----------------------------------
# https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html
# https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html


# Validating Clusters ------------------------------------------------------
# All clustering methods will produce **some** clusters, even if there is no
# real or meaningful structure in the data. So, it is important to validate the
# clusters. Read more about this here:
# https://www.fharrell.com/post/cluster/

# We will be looking at the k-mean results, but all of these methods can be
# applied to the hierarchical clustering results as well.

## Internal Validation? -------------------------------------------------
# How "good" is the clustering?
# There are several metrics to evaluate clustering quality on the training data.

### Silhouette width ----------------------------
# Silhouette width measures how similar an observation is to its own cluster
# compared to other clusters. The silhouette value ranges from -1 to 1, where a
# value close to 1 indicates that the observation is well clustered, a value
# close to 0 indicates that the observation is on the boundary between two
# clusters, and a value close to -1 indicates that the observation may have been
# assigned to the wrong cluster.

sil_km = (
    pl.DataFrame(
        {
            "cluster": km_cluster,
            # k-means uses Euclidean distance
            "silhouette_width": silhouette_samples(USArrests_z, km_cluster),
        }
    )
    .sort("cluster", "silhouette_width")
    .with_row_index("id")
)

(
    ggplot(sil_km, aes("id", "silhouette_width", fill="cluster"))
    + geom_col()
    + geom_hline(yintercept=[0.3, 0.5], linetype="dashed")
    + facet_grid("cluster ~ .", scales="free_y")
    + coord_flip()
    # (the observations' ids are meaningless, so remove them)
    + theme(axis_text_y=element_blank(), axis_ticks_major_y=element_blank())
).show()
# (Negative silhouette values indicate that some observations may have been
# assigned to the wrong cluster.)

display(sil_km.group_by("cluster").agg(pl.col("silhouette_width").mean()))
# Overall the values are adequate (sil>~0.3), but not amazing (ideally we would
# want sil>0.5)...


### Cluster stability ----------------------------
# Are the clusters stable to small perturbations in the data? In other words,
# if we re-sample the data, will we get similar clusters?

# Stability measures such as the Jaccard index (bootstrapped) and prediction
# strength are common ways to assess this.

# Unfortunately... Python's support for cluster stability analysis is limited
# (i.e., it is virtually non-existent). See the R script for more info.


## External Validation? -------------------------------------------------
# Are these clusters *useful*?
# So far we've seen how the clusters map *back onto* the variables that went
# into the clustering - but these results are trivial. The question is can these
# clusters be used to tell us something new about other variables?

# Let's compare them to some data about the states:
states_info = pl.read_csv("states_vote1981.csv").join(
    USArrests, on="state", how="left"
)
display(states_info.head())


# Are the clusters related to voting for Reagan in 1981?
(
    ggplot(states_info, aes("km_cluster", "margin_pct", fill="km_cluster"))
    + geom_hline(yintercept=0)
    + geom_violin()
    + scale_y_continuous(name="% margin voted for Reagan")
    + coord_flip()
).show()
# What can we learn from this?

# Compare cluster means ---------------------------------------------------
# Looking at the cluster centers form k-means:
display(km_centroids)
# Do the clusters differ on the variables that went into the clustering?

# Do clusters 1 and 2 actually differ on these variables?
# We can't just compute t-tests, because that would be doing post-selection
# inference - the clusters are defined based on the distance on these variables,
# so of course they will differ!

# Unfortunately... Python's support for cluster comparison is limited
# (i.e., it is virtually non-existent). See the R script for more info.
