#define _CRT_SECURE_NO_WARNINGS

#include <mpi.h>

#include <ctype.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DATASET_NAME "Skin Segmentation"
#define DEFAULT_DATASET_PATH "dataset/Skin_NonSkin.txt"

#define NUM_FEATURES 3
#define NUM_CLASSES 2
#define MAX_DEPTH 5
#define NUM_THRESHOLDS 20
#define MAX_NODES ((1 << (MAX_DEPTH + 1)) - 1)
#define MIN_GAIN 1.0e-12
#define TRAIN_SPLIT_PERCENT 80

typedef struct TreeNode {
    int is_leaf;
    int prediction;
    int feature;
    double threshold;
    int left;
    int right;
    int depth;
    long long samples;
    long long class_counts[NUM_CLASSES];
} TreeNode;

static const char *FEATURE_NAMES[NUM_FEATURES] = {"B", "G", "R"};
static const char *CLASS_NAMES[NUM_CLASSES] = {"non-skin", "skin"};

/* Abort the whole MPI job instead of letting only one rank fail silently. */
static void die_mpi(const char *message, MPI_Comm comm)
{
    int rank;
    /* Identify rank 0 so only one process prints the shared fatal error. */
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        fprintf(stderr, "Error: %s\n", message);
    }
    MPI_Abort(comm, 1);
}

static void *checked_malloc(size_t size, MPI_Comm comm)
{
    void *ptr;

    if (size == 0) {
        size = 1;
    }

    ptr = malloc(size);
    if (ptr == NULL) {
        die_mpi("memory allocation failed", comm);
    }
    return ptr;
}

static int parse_double_token(const char *token, double *value)
{
    char *endptr;

    if (token == NULL || token[0] == '\0') {
        return 0;
    }

    *value = strtod(token, &endptr);
    return endptr != token && *endptr == '\0';
}

static int parse_label_token(const char *token, int *label)
{
    char lower[64];
    char *endptr;
    long raw;
    size_t i;
    size_t n;

    if (token == NULL || token[0] == '\0') {
        return 0;
    }

    n = strlen(token);
    if (n >= sizeof(lower)) {
        n = sizeof(lower) - 1;
    }

    for (i = 0; i < n; ++i) {
        lower[i] = (char)tolower((unsigned char)token[i]);
    }
    lower[n] = '\0';

    if (strstr(lower, "non") != NULL) {
        *label = 0;
        return 1;
    }
    if (strstr(lower, "skin") != NULL) {
        *label = 1;
        return 1;
    }

    raw = strtol(token, &endptr, 10);
    if (endptr == token || *endptr != '\0') {
        return 0;
    }

    /*
       UCI Skin Segmentation commonly uses 1 = skin and 2 = non-skin.
       The project uses normalized binary classes: 0 = non-skin, 1 = skin.
    */
    if (raw == 0) {
        *label = 0;
        return 1;
    }
    if (raw == 1) {
        *label = 1;
        return 1;
    }
    if (raw == 2) {
        *label = 0;
        return 1;
    }

    return 0;
}

static int read_dataset(
    const char *path,
    double **features_out,
    int **labels_out,
    int *rows_out,
    int *skipped_out)
{
    FILE *file;
    char line[1024];
    int capacity;
    int rows;
    int skipped;
    double *features;
    int *labels;

    file = fopen(path, "r");
    if (file == NULL) {
        return 0;
    }

    capacity = 4096;
    rows = 0;
    skipped = 0;
    features = (double *)malloc((size_t)capacity * NUM_FEATURES * sizeof(double));
    labels = (int *)malloc((size_t)capacity * sizeof(int));

    if (features == NULL || labels == NULL) {
        free(features);
        free(labels);
        fclose(file);
        return 0;
    }

    while (fgets(line, sizeof(line), file) != NULL) {
        char *tokens[4];
        char *cursor;
        int token_count;
        int feature;
        double parsed_features[NUM_FEATURES];
        int parsed_label;

        /*
           The dataset is normally tab or space separated. Commas are accepted
           as a convenience, and non-numeric rows are skipped as possible headers.
        */
        token_count = 0;
        cursor = strtok(line, " \t\r\n,");
        while (cursor != NULL && token_count < 4) {
            tokens[token_count] = cursor;
            token_count++;
            cursor = strtok(NULL, " \t\r\n,");
        }

        if (token_count < 4) {
            skipped++;
            continue;
        }

        for (feature = 0; feature < NUM_FEATURES; ++feature) {
            if (!parse_double_token(tokens[feature], &parsed_features[feature])) {
                break;
            }
        }

        if (feature != NUM_FEATURES || !parse_label_token(tokens[3], &parsed_label)) {
            skipped++;
            continue;
        }

        if (rows == capacity) {
            int new_capacity;
            double *new_features;
            int *new_labels;

            new_capacity = capacity * 2;
            new_features = (double *)malloc(
                (size_t)new_capacity * NUM_FEATURES * sizeof(double));
            new_labels = (int *)malloc((size_t)new_capacity * sizeof(int));

            if (new_features == NULL || new_labels == NULL) {
                free(new_features);
                free(new_labels);
                free(features);
                free(labels);
                fclose(file);
                return 0;
            }

            memcpy(
                new_features,
                features,
                (size_t)rows * NUM_FEATURES * sizeof(double));
            memcpy(new_labels, labels, (size_t)rows * sizeof(int));
            free(features);
            free(labels);
            features = new_features;
            labels = new_labels;
            capacity = new_capacity;
        }

        for (feature = 0; feature < NUM_FEATURES; ++feature) {
            features[rows * NUM_FEATURES + feature] = parsed_features[feature];
        }
        labels[rows] = parsed_label;
        rows++;
    }

    fclose(file);

    *features_out = features;
    *labels_out = labels;
    *rows_out = rows;
    *skipped_out = skipped;
    return rows > 0;
}

static int split_dataset_80_20(
    const double *features,
    const int *labels,
    int total_rows,
    double **train_features_out,
    int **train_labels_out,
    int *train_rows_out,
    double **test_features_out,
    int **test_labels_out,
    int *test_rows_out)
{
    double *train_features;
    double *test_features;
    int *train_labels;
    int *test_labels;
    int train_rows;
    int test_rows;
    int i;

    train_features = (double *)malloc((size_t)total_rows * NUM_FEATURES * sizeof(double));
    test_features = (double *)malloc((size_t)total_rows * NUM_FEATURES * sizeof(double));
    train_labels = (int *)malloc((size_t)total_rows * sizeof(int));
    test_labels = (int *)malloc((size_t)total_rows * sizeof(int));

    if (train_features == NULL || test_features == NULL ||
        train_labels == NULL || test_labels == NULL) {
        free(train_features);
        free(test_features);
        free(train_labels);
        free(test_labels);
        return 0;
    }

    train_rows = 0;
    test_rows = 0;

    /*
       Use an interleaved deterministic hold-out split instead of taking the
       final 20% as test data. The source file can be class ordered, so every
       fifth row is held out while the other four rows are used for training.
    */
    for (i = 0; i < total_rows; ++i) {
        int feature;

        if ((i + 1) % 5 == 0) {
            for (feature = 0; feature < NUM_FEATURES; ++feature) {
                test_features[test_rows * NUM_FEATURES + feature] =
                    features[i * NUM_FEATURES + feature];
            }
            test_labels[test_rows] = labels[i];
            test_rows++;
        } else {
            for (feature = 0; feature < NUM_FEATURES; ++feature) {
                train_features[train_rows * NUM_FEATURES + feature] =
                    features[i * NUM_FEATURES + feature];
            }
            train_labels[train_rows] = labels[i];
            train_rows++;
        }
    }

    if (train_rows == 0 || test_rows == 0) {
        free(train_features);
        free(test_features);
        free(train_labels);
        free(test_labels);
        return 0;
    }

    *train_features_out = train_features;
    *train_labels_out = train_labels;
    *train_rows_out = train_rows;
    *test_features_out = test_features;
    *test_labels_out = test_labels;
    *test_rows_out = test_rows;
    return 1;
}

static double gini_from_counts(long long class0, long long class1)
{
    double total;
    double p0;
    double p1;

    total = (double)(class0 + class1);
    if (total <= 0.0) {
        return 0.0;
    }

    p0 = (double)class0 / total;
    p1 = (double)class1 / total;
    return 1.0 - (p0 * p0 + p1 * p1);
}

static int majority_class(const long long counts[NUM_CLASSES])
{
    if (counts[1] >= counts[0]) {
        return 1;
    }
    return 0;
}

static void compute_local_node_counts(
    const int *local_labels,
    const int *indices,
    int index_count,
    long long counts[NUM_CLASSES])
{
    int i;

    counts[0] = 0;
    counts[1] = 0;
    for (i = 0; i < index_count; ++i) {
        int label;
        label = local_labels[indices[i]];
        if (label == 0) {
            counts[0]++;
        } else {
            counts[1]++;
        }
    }
}

static int build_tree_recursive(
    TreeNode *tree,
    int *node_count,
    const double *local_features,
    const int *local_labels,
    const int *indices,
    int index_count,
    int depth,
    MPI_Comm comm)
{
    int node_index;
    TreeNode *node;
    long long local_counts[NUM_CLASSES];
    long long global_counts[NUM_CLASSES];
    long long global_samples;
    double parent_gini;
    double local_min[NUM_FEATURES];
    double local_max[NUM_FEATURES];
    double global_min[NUM_FEATURES];
    double global_max[NUM_FEATURES];
    long long local_stats[NUM_FEATURES * NUM_THRESHOLDS * 4];
    long long global_stats[NUM_FEATURES * NUM_THRESHOLDS * 4];
    int best_feature;
    int best_threshold_index;
    double best_threshold;
    double best_weighted_gini;
    double best_gain;
    int f;
    int q;
    int i;
    int stat_count;

    node_index = *node_count;
    *node_count = *node_count + 1;
    node = &tree[node_index];

    node->is_leaf = 1;
    node->prediction = 0;
    node->feature = -1;
    node->threshold = 0.0;
    node->left = -1;
    node->right = -1;
    node->depth = depth;
    node->samples = 0;
    node->class_counts[0] = 0;
    node->class_counts[1] = 0;

    /*
       A node is represented by the subset of this rank's local training rows
       reaching it. Test rows are never passed into this training function.
    */
    compute_local_node_counts(local_labels, indices, index_count, local_counts);
    /*
       All ranks need identical class counts at the node to make the same leaf
       or split decision, so local counts are summed and returned to every rank.
    */
    MPI_Allreduce(local_counts, global_counts, NUM_CLASSES, MPI_LONG_LONG, MPI_SUM, comm);

    global_samples = global_counts[0] + global_counts[1];
    node->samples = global_samples;
    node->class_counts[0] = global_counts[0];
    node->class_counts[1] = global_counts[1];
    node->prediction = majority_class(global_counts);

    if (depth >= MAX_DEPTH ||
        global_samples == 0 ||
        global_counts[0] == 0 ||
        global_counts[1] == 0 ||
        *node_count >= MAX_NODES) {
        return node_index;
    }

    for (f = 0; f < NUM_FEATURES; ++f) {
        local_min[f] = DBL_MAX;
        local_max[f] = -DBL_MAX;
    }

    for (i = 0; i < index_count; ++i) {
        int row;

        row = indices[i];
        for (f = 0; f < NUM_FEATURES; ++f) {
            double value;

            value = local_features[row * NUM_FEATURES + f];
            if (value < local_min[f]) {
                local_min[f] = value;
            }
            if (value > local_max[f]) {
                local_max[f] = value;
            }
        }
    }

    /*
       Candidate thresholds must be based on the full training subset reaching
       this node, so local min/max values are reduced into global min/max values
       that every rank receives.
    */
    MPI_Allreduce(local_min, global_min, NUM_FEATURES, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(local_max, global_max, NUM_FEATURES, MPI_DOUBLE, MPI_MAX, comm);

    stat_count = NUM_FEATURES * NUM_THRESHOLDS * 4;
    for (i = 0; i < stat_count; ++i) {
        local_stats[i] = 0;
        global_stats[i] = 0;
    }

    /*
       Each rank evaluates every candidate split only on its own local training
       rows and accumulates local left/right class counts in local_stats.
    */
    for (f = 0; f < NUM_FEATURES; ++f) {
        double range;

        range = global_max[f] - global_min[f];
        if (range <= 0.0 || global_min[f] == DBL_MAX || global_max[f] == -DBL_MAX) {
            continue;
        }

        for (q = 0; q < NUM_THRESHOLDS; ++q) {
            double threshold;

            threshold = global_min[f] +
                (((double)(q + 1)) / ((double)NUM_THRESHOLDS + 1.0)) * range;

            for (i = 0; i < index_count; ++i) {
                int row;
                int label;
                int side;
                int offset;
                double value;

                row = indices[i];
                label = local_labels[row];
                value = local_features[row * NUM_FEATURES + f];
                side = (value <= threshold) ? 0 : 1;
                offset = ((f * NUM_THRESHOLDS + q) * 4) + (side * 2) + label;
                local_stats[offset]++;
            }
        }
    }

    /*
       Split statistics are summed across ranks and returned to all ranks.
       Because every rank receives the same global_stats array, every rank
       chooses the same best split and builds the same global tree.
    */
    MPI_Allreduce(local_stats, global_stats, stat_count, MPI_LONG_LONG, MPI_SUM, comm);

    parent_gini = gini_from_counts(global_counts[0], global_counts[1]);
    best_feature = -1;
    best_threshold_index = -1;
    best_threshold = 0.0;
    best_weighted_gini = DBL_MAX;
    best_gain = 0.0;

    for (f = 0; f < NUM_FEATURES; ++f) {
        double range;

        range = global_max[f] - global_min[f];
        if (range <= 0.0 || global_min[f] == DBL_MAX || global_max[f] == -DBL_MAX) {
            continue;
        }

        for (q = 0; q < NUM_THRESHOLDS; ++q) {
            int base;
            long long left0;
            long long left1;
            long long right0;
            long long right1;
            long long left_total;
            long long right_total;
            double weighted_gini;
            double gain;

            base = (f * NUM_THRESHOLDS + q) * 4;
            left0 = global_stats[base + 0];
            left1 = global_stats[base + 1];
            right0 = global_stats[base + 2];
            right1 = global_stats[base + 3];
            left_total = left0 + left1;
            right_total = right0 + right1;

            if (left_total == 0 || right_total == 0) {
                continue;
            }

            weighted_gini =
                ((double)left_total / (double)global_samples) *
                    gini_from_counts(left0, left1) +
                ((double)right_total / (double)global_samples) *
                    gini_from_counts(right0, right1);
            gain = parent_gini - weighted_gini;

            if (best_feature < 0 ||
                weighted_gini < best_weighted_gini ||
                (weighted_gini == best_weighted_gini && f < best_feature)) {
                best_feature = f;
                best_threshold_index = q;
                best_weighted_gini = weighted_gini;
                best_gain = gain;
            }
        }
    }

    if (best_feature < 0 || best_gain <= MIN_GAIN) {
        return node_index;
    }

    best_threshold = global_min[best_feature] +
        (((double)(best_threshold_index + 1)) / ((double)NUM_THRESHOLDS + 1.0)) *
            (global_max[best_feature] - global_min[best_feature]);

    node->is_leaf = 0;
    node->feature = best_feature;
    node->threshold = best_threshold;

    {
        int *left_indices;
        int *right_indices;
        int left_count;
        int right_count;

        left_indices = (int *)checked_malloc((size_t)index_count * sizeof(int), comm);
        right_indices = (int *)checked_malloc((size_t)index_count * sizeof(int), comm);
        left_count = 0;
        right_count = 0;

        for (i = 0; i < index_count; ++i) {
            int row;
            double value;

            row = indices[i];
            value = local_features[row * NUM_FEATURES + best_feature];
            if (value <= best_threshold) {
                left_indices[left_count] = row;
                left_count++;
            } else {
                right_indices[right_count] = row;
                right_count++;
            }
        }

        node->left = build_tree_recursive(
            tree,
            node_count,
            local_features,
            local_labels,
            left_indices,
            left_count,
            depth + 1,
            comm);

        node->right = build_tree_recursive(
            tree,
            node_count,
            local_features,
            local_labels,
            right_indices,
            right_count,
            depth + 1,
            comm);

        free(left_indices);
        free(right_indices);
    }

    return node_index;
}

static int predict_one(const TreeNode *tree, const double *row_features)
{
    int node_index;

    node_index = 0;
    while (!tree[node_index].is_leaf) {
        int feature;
        double threshold;

        feature = tree[node_index].feature;
        threshold = tree[node_index].threshold;
        if (row_features[feature] <= threshold) {
            node_index = tree[node_index].left;
        } else {
            node_index = tree[node_index].right;
        }
    }

    return tree[node_index].prediction;
}

static long long local_correct_predictions(
    const TreeNode *tree,
    const double *local_features,
    const int *local_labels,
    int local_rows)
{
    long long correct;
    int i;

    correct = 0;
    for (i = 0; i < local_rows; ++i) {
        int predicted;

        predicted = predict_one(tree, &local_features[i * NUM_FEATURES]);
        if (predicted == local_labels[i]) {
            correct++;
        }
    }

    return correct;
}

static void print_tree_recursive(const TreeNode *tree, int node_index, const char *path)
{
    const TreeNode *node;
    char left_path[128];
    char right_path[128];

    node = &tree[node_index];

    if (node->depth == 0) {
        printf("Depth 0 root node: ");
    } else {
        printf("Depth %d %s node: ", node->depth, path);
    }

    if (node->is_leaf) {
        printf(
            "leaf -> predict %s (samples: %lld, non-skin: %lld, skin: %lld)\n",
            CLASS_NAMES[node->prediction],
            node->samples,
            node->class_counts[0],
            node->class_counts[1]);
        return;
    }

    printf(
        "feature %s <= %.6f (samples: %lld, non-skin: %lld, skin: %lld)\n",
        FEATURE_NAMES[node->feature],
        node->threshold,
        node->samples,
        node->class_counts[0],
        node->class_counts[1]);

    if (node->depth == 0) {
        strcpy(left_path, "left");
        strcpy(right_path, "right");
    } else {
        snprintf(left_path, sizeof(left_path), "%s-left", path);
        snprintf(right_path, sizeof(right_path), "%s-right", path);
    }

    print_tree_recursive(tree, node->left, left_path);
    print_tree_recursive(tree, node->right, right_path);
}

static void fill_counts_and_displacements(
    int total_rows,
    int world_size,
    int *row_counts,
    int *row_displacements,
    int *feature_counts,
    int *feature_displacements)
{
    int rank;
    int base;
    int remainder;
    int offset;

    base = total_rows / world_size;
    remainder = total_rows % world_size;
    offset = 0;

    for (rank = 0; rank < world_size; ++rank) {
        /*
           row_counts are label send counts, because each row has one label.
           feature_counts are feature send counts, because each row contributes
           NUM_FEATURES flat feature values. Displacements use the same units.
        */
        row_counts[rank] = base + (rank < remainder ? 1 : 0);
        row_displacements[rank] = offset;
        feature_counts[rank] = row_counts[rank] * NUM_FEATURES;
        feature_displacements[rank] = offset * NUM_FEATURES;
        offset += row_counts[rank];
    }
}

int main(int argc, char **argv)
{
    int rank;
    int world_size;
    const char *dataset_path;
    double *all_features;
    double *train_features;
    double *test_features;
    int *all_labels;
    int *train_labels;
    int *test_labels;
    int total_rows;
    int train_rows;
    int test_rows;
    int skipped_rows;
    int metadata[7];
    int *train_row_counts;
    int *train_row_displacements;
    int *train_feature_counts;
    int *train_feature_displacements;
    int *test_row_counts;
    int *test_row_displacements;
    int *test_feature_counts;
    int *test_feature_displacements;
    int local_train_rows;
    int local_test_rows;
    double *local_train_features;
    double *local_test_features;
    int *local_train_labels;
    int *local_test_labels;
    int *local_train_indices;
    int *gathered_train_rows;
    int *gathered_test_rows;
    long long local_train_class_counts[NUM_CLASSES];
    long long global_train_class_counts[NUM_CLASSES];
    long long local_test_class_counts[NUM_CLASSES];
    long long global_test_class_counts[NUM_CLASSES];
    TreeNode tree[MAX_NODES];
    int node_count;
    long long local_correct;
    long long global_correct;
    long long local_total;
    long long global_total;
    double local_start;
    double local_end;
    double local_elapsed;
    double max_elapsed;
    int i;

    /* Start MPI before any rank-specific work can be assigned. */
    MPI_Init(&argc, &argv);
    /* Each process needs its rank to decide root-only I/O and output duties. */
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    /* The communicator size determines how rows are partitioned across ranks. */
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    dataset_path = DEFAULT_DATASET_PATH;
    if (argc >= 2) {
        dataset_path = argv[1];
    }

    all_features = NULL;
    train_features = NULL;
    test_features = NULL;
    all_labels = NULL;
    train_labels = NULL;
    test_labels = NULL;
    total_rows = 0;
    train_rows = 0;
    test_rows = 0;
    skipped_rows = 0;

    if (rank == 0) {
        /*
           Rank 0 owns dataset file I/O and prepares train/test arrays, but the
           tree training itself is not rank-0-only; all ranks train after Scatterv.
        */
        if (!read_dataset(dataset_path, &all_features, &all_labels, &total_rows, &skipped_rows)) {
            fprintf(stderr, "Error: could not read dataset from %s\n", dataset_path);
            metadata[0] = -1;
        } else if (!split_dataset_80_20(
                       all_features,
                       all_labels,
                       total_rows,
                       &train_features,
                       &train_labels,
                       &train_rows,
                       &test_features,
                       &test_labels,
                       &test_rows)) {
            fprintf(stderr, "Error: could not create 80/20 train/test split\n");
            metadata[0] = -1;
        } else {
            metadata[0] = total_rows;
            metadata[1] = train_rows;
            metadata[2] = test_rows;
        }
        metadata[3] = NUM_FEATURES;
        metadata[4] = NUM_CLASSES;
        metadata[5] = MAX_DEPTH;
        metadata[6] = NUM_THRESHOLDS;
    }

    /*
       Broadcast split sizes and model metadata so every rank can allocate the
       correct local train/test buffers before data distribution.
    */
    MPI_Bcast(metadata, 7, MPI_INT, 0, MPI_COMM_WORLD);
    if (metadata[0] <= 0) {
        /* Shut down MPI cleanly on all ranks when rank 0 could not prepare data. */
        MPI_Finalize();
        return 1;
    }

    total_rows = metadata[0];
    train_rows = metadata[1];
    test_rows = metadata[2];

    train_row_counts = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
    train_row_displacements = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
    train_feature_counts = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
    train_feature_displacements = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
    test_row_counts = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
    test_row_displacements = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
    test_feature_counts = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
    test_feature_displacements = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);

    /*
       Prepare train row counts/displacements for labels and train feature
       counts/displacements for the flat feature matrix used by MPI_Scatterv.
    */
    fill_counts_and_displacements(
        train_rows,
        world_size,
        train_row_counts,
        train_row_displacements,
        train_feature_counts,
        train_feature_displacements);

    /*
       Prepare the same count/displacement arrays for the held-out test split;
       test rows are scattered only for prediction, not for split selection.
    */
    fill_counts_and_displacements(
        test_rows,
        world_size,
        test_row_counts,
        test_row_displacements,
        test_feature_counts,
        test_feature_displacements);

    local_train_rows = train_row_counts[rank];
    local_test_rows = test_row_counts[rank];
    local_train_features = (double *)checked_malloc(
        (size_t)local_train_rows * NUM_FEATURES * sizeof(double),
        MPI_COMM_WORLD);
    local_test_features = (double *)checked_malloc(
        (size_t)local_test_rows * NUM_FEATURES * sizeof(double),
        MPI_COMM_WORLD);
    local_train_labels = (int *)checked_malloc(
        (size_t)local_train_rows * sizeof(int),
        MPI_COMM_WORLD);
    local_test_labels = (int *)checked_malloc(
        (size_t)local_test_rows * sizeof(int),
        MPI_COMM_WORLD);

    /*
       MPI_Scatterv is used instead of MPI_Scatter because train row counts may
       not divide evenly across processes. Feature counts are row counts times
       NUM_FEATURES because features are stored as a flat array.
    */
    MPI_Scatterv(
        train_features,
        train_feature_counts,
        train_feature_displacements,
        MPI_DOUBLE,
        local_train_features,
        local_train_rows * NUM_FEATURES,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD);

    /*
       Training labels use row counts directly: one integer label per local
       training row.
    */
    MPI_Scatterv(
        train_labels,
        train_row_counts,
        train_row_displacements,
        MPI_INT,
        local_train_labels,
        local_train_rows,
        MPI_INT,
        0,
        MPI_COMM_WORLD);

    /*
       Test features are also scattered with Scatterv so prediction work is
       distributed even when the test split is not evenly divisible.
    */
    MPI_Scatterv(
        test_features,
        test_feature_counts,
        test_feature_displacements,
        MPI_DOUBLE,
        local_test_features,
        local_test_rows * NUM_FEATURES,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD);

    /*
       Test labels are scattered separately and used only after the tree is
       built, when each rank evaluates its local held-out test rows.
    */
    MPI_Scatterv(
        test_labels,
        test_row_counts,
        test_row_displacements,
        MPI_INT,
        local_test_labels,
        local_test_rows,
        MPI_INT,
        0,
        MPI_COMM_WORLD);

    gathered_train_rows = NULL;
    gathered_test_rows = NULL;
    if (rank == 0) {
        gathered_train_rows = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
        gathered_test_rows = (int *)checked_malloc((size_t)world_size * sizeof(int), MPI_COMM_WORLD);
    }
    /*
       MPI_Gather is only for reporting row distribution on rank 0; it does not
       feed training decisions or accuracy calculations.
    */
    MPI_Gather(&local_train_rows, 1, MPI_INT, gathered_train_rows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Gather(&local_test_rows, 1, MPI_INT, gathered_test_rows, 1, MPI_INT, 0, MPI_COMM_WORLD);

    local_train_class_counts[0] = 0;
    local_train_class_counts[1] = 0;
    for (i = 0; i < local_train_rows; ++i) {
        if (local_train_labels[i] == 0) {
            local_train_class_counts[0]++;
        } else {
            local_train_class_counts[1]++;
        }
    }

    local_test_class_counts[0] = 0;
    local_test_class_counts[1] = 0;
    for (i = 0; i < local_test_rows; ++i) {
        if (local_test_labels[i] == 0) {
            local_test_class_counts[0]++;
        } else {
            local_test_class_counts[1]++;
        }
    }

    /*
       All ranks contribute local train class counts so rank 0 can report the
       global training distribution and every rank has the same validation data.
    */
    MPI_Allreduce(
        local_train_class_counts,
        global_train_class_counts,
        NUM_CLASSES,
        MPI_LONG_LONG,
        MPI_SUM,
        MPI_COMM_WORLD);

    /*
       Test class counts are reduced separately for reporting only; they are not
       used during tree construction.
    */
    MPI_Allreduce(
        local_test_class_counts,
        global_test_class_counts,
        NUM_CLASSES,
        MPI_LONG_LONG,
        MPI_SUM,
        MPI_COMM_WORLD);

    local_train_indices = (int *)checked_malloc((size_t)local_train_rows * sizeof(int), MPI_COMM_WORLD);
    for (i = 0; i < local_train_rows; ++i) {
        local_train_indices[i] = i;
    }

    /*
       Synchronize before timing so all ranks measure from the same point after
       file I/O, splitting, Scatterv, Gather, and reporting reductions are done.
    */
    MPI_Barrier(MPI_COMM_WORLD);
    /*
       MPI_Wtime measures only the training + held-out prediction section below.
    */
    local_start = MPI_Wtime();

    node_count = 0;
    build_tree_recursive(
        tree,
        &node_count,
        local_train_features,
        local_train_labels,
        local_train_indices,
        local_train_rows,
        0,
        MPI_COMM_WORLD);

    local_correct = local_correct_predictions(
        tree,
        local_test_features,
        local_test_labels,
        local_test_rows);
    local_total = (long long)local_test_rows;

    /* Stop the local timer immediately after this rank finishes prediction. */
    local_end = MPI_Wtime();
    local_elapsed = local_end - local_start;

    /*
       Sum local correct predictions and local test totals into global accuracy
       values on rank 0.
    */
    MPI_Reduce(&local_correct, &global_correct, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total, &global_total, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    /*
       The MPI wall-clock runtime is limited by the slowest rank, so report the
       maximum elapsed training + prediction time across all ranks.
    */
    MPI_Reduce(&local_elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double accuracy;

        accuracy = 100.0 * (double)global_correct / (double)global_total;

        printf("Dataset: %s\n", DATASET_NAME);
        printf("Rows: %d\n", total_rows);
        printf("Training rows: %d\n", train_rows);
        printf("Test rows: %d\n", test_rows);
        printf("Features: %d\n", NUM_FEATURES);
        printf("Classes: %d\n", NUM_CLASSES);
        printf("Processes: %d\n", world_size);
        printf("Row distribution:\n");
        for (i = 0; i < world_size; ++i) {
            printf(
                "  Process %d: %d train rows, %d test rows\n",
                i,
                gathered_train_rows[i],
                gathered_test_rows[i]);
        }
        printf("Training class distribution:\n");
        printf("  non-skin: %lld\n", global_train_class_counts[0]);
        printf("  skin: %lld\n", global_train_class_counts[1]);
        printf("Test class distribution:\n");
        printf("  non-skin: %lld\n", global_test_class_counts[0]);
        printf("  skin: %lld\n", global_test_class_counts[1]);
        printf("Tree configuration:\n");
        printf("  MAX_DEPTH: %d\n", MAX_DEPTH);
        printf("  NUM_THRESHOLDS: %d\n", NUM_THRESHOLDS);
        print_tree_recursive(tree, 0, "root");
        printf("Test accuracy: %.2f %%\n", accuracy);
        printf("Execution time (training + prediction): %.6f seconds\n", max_elapsed);

        if (skipped_rows > 0) {
            printf("Skipped rows while parsing: %d\n", skipped_rows);
        }
    }

    free(local_train_indices);
    free(local_train_features);
    free(local_test_features);
    free(local_train_labels);
    free(local_test_labels);
    free(train_row_counts);
    free(train_row_displacements);
    free(train_feature_counts);
    free(train_feature_displacements);
    free(test_row_counts);
    free(test_row_displacements);
    free(test_feature_counts);
    free(test_feature_displacements);
    free(gathered_train_rows);
    free(gathered_test_rows);
    free(all_features);
    free(train_features);
    free(test_features);
    free(all_labels);
    free(train_labels);
    free(test_labels);

    /* Release MPI resources after all collectives and root-only output finish. */
    MPI_Finalize();
    return 0;
}
