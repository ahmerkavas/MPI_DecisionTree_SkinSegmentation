# MPI Decision Tree Skin Segmentation

![C](https://img.shields.io/badge/C-00599C?style=for-the-badge&logo=c&logoColor=white)
![MPI](https://img.shields.io/badge/MPI-Parallel%20Computing-blue?style=for-the-badge)
![MS-MPI](https://img.shields.io/badge/MS--MPI-Windows-0078D4?style=for-the-badge&logo=windows&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-10%2F11-0078D4?style=for-the-badge&logo=windows&logoColor=white)
![Skin Segmentation](https://img.shields.io/badge/Dataset-Skin%20Segmentation-green?style=for-the-badge)
![Decision Tree](https://img.shields.io/badge/Model-Decision%20Tree-orange?style=for-the-badge)
![MIT License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

This project implements a parallel Decision Tree classifier in C with MPI for the Skin Segmentation dataset. It is designed as a larger-dataset version of a Wine Quality MPI Decision Tree assignment, with meaningful MPI collectives for data distribution, global split statistics, timing, and final accuracy aggregation.

## Dataset

The dataset is the Skin Segmentation dataset, commonly provided as `Skin_NonSkin.txt`.

Dataset source: UCI Machine Learning Repository - Skin Segmentation Dataset.

- Rows: approximately 245,057
- Features: 3
- Feature columns: `B`, `G`, `R`
- Label column: binary skin / non-skin class
- Format: whitespace-separated values, usually spaces or tabs
- Header: optional; non-numeric/header rows are skipped safely

Expected project location:

```text
dataset/Skin_NonSkin.txt
```

You can also pass a custom dataset path as the first program argument.

## Project Structure

```text
MPI_DecisionTree_SkinSegmentation/
|-- dataset/
|   `-- Skin_NonSkin.txt
|-- images/
|   |-- speedup.png
|   `-- efficiency.png
|-- src/
|   `-- main.c
|-- .gitignore
|-- LICENSE
`-- README.md
```

## Train/Test Split

The dataset is split before MPI training begins:

- Training set: 80% of rows, 196,046 samples
- Test set: 20% of rows, 49,011 samples
- Split method: deterministic interleaved hold-out, where every fifth row is used for testing

The interleaved split avoids using the final 20% as the test set because the source dataset may be class ordered. The Decision Tree is trained only on the training set, and the reported accuracy is measured only on the held-out test set.

The resulting class proportions are similar across the two splits:

| Split | Non-skin | Skin |
|---|---:|---:|
| Training | 79.2457% | 20.7543% |
| Test | 79.2475% | 20.7525% |

## Class Mapping

The program normalizes labels to two classes:

For `Skin_NonSkin.txt`, raw label `1` means skin and raw label `2` means non-skin.

| Raw label | Normalized class | Meaning |
|---:|---:|---|
| `1` | `1` | skin |
| `2` | `0` | non-skin |
| `0` | `0` | non-skin |

Text labels are also handled defensively:

- values containing `non` map to class `0`
- values containing `skin` map to class `1`

## Model Configuration

The classifier is a binary Decision Tree using Gini impurity.

```c
#define MAX_DEPTH 5
#define NUM_THRESHOLDS 20
```

Thresholds are generated from each feature's global minimum and maximum at the current tree node:

```text
threshold = min + ((q + 1) / (NUM_THRESHOLDS + 1.0)) * (max - min)
```

Leaf nodes predict the majority class based on global class counts for that node.

## MPI Design

Rank 0 reads the dataset from disk, creates the 80/20 train/test split, and stores feature matrices as flat `double` arrays and labels as flat `int` arrays.

Training and test rows are partitioned across MPI processes with `MPI_Scatterv`, so neither split needs to divide evenly by process count. Each process computes local training statistics from its own training partition, while global tree decisions are made with collective reductions. Every rank builds the same tree structure because all split statistics are reduced globally. Accuracy is evaluated only on each rank's local test partition, then reduced globally.

### Used MPI Collective Functions

- `MPI_Bcast`: broadcasts dataset metadata and model configuration.
- `MPI_Scatterv`: distributes uneven train and test row partitions for features and labels.
- `MPI_Gather`: gathers each rank's received row count for reporting.
- `MPI_Allreduce`: computes global class counts, feature min/max values, and split statistics during training.
- `MPI_Reduce`: aggregates held-out test correct predictions, evaluated test rows, and maximum execution time.

Timing uses `MPI_Barrier` before `MPI_Wtime`. The reported execution time is training plus test-set prediction time only. It excludes dataset file I/O, train/test splitting, initial `MPI_Scatterv` distribution, row-count reporting, and class-distribution reporting. The printed time is the slowest rank time using `MPI_Reduce` with `MPI_MAX`.

## Compile on Windows with MS-MPI

Open the Visual Studio Developer Command Prompt or a terminal where `cl.exe` and MS-MPI are available.

```bat
cl /I"%MSMPI_INC%" src\main.c /link /LIBPATH:"%MSMPI_LIB64%" msmpi.lib /OUT:main.exe
```

If your MS-MPI installation path is not available through environment variables, use the explicit include and library paths, for example:

```bat
cl /I"C:\Program Files (x86)\Microsoft SDKs\MPI\Include" src\main.c /link /LIBPATH:"C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64" msmpi.lib /OUT:main.exe
```

## Run

```bat
mpiexec -n 1 main.exe
mpiexec -n 2 main.exe
mpiexec -n 4 main.exe
mpiexec -n 8 main.exe
```

With a custom dataset path:

```bat
mpiexec -n 4 main.exe dataset\Skin_NonSkin.txt
```

## Example Output

```text
Dataset: Skin Segmentation
Rows: 245057
Training rows: 196046
Test rows: 49011
Features: 3
Classes: 2
Processes: 4
Row distribution:
  Process 0: 49012 train rows, 12253 test rows
  Process 1: 49012 train rows, 12253 test rows
  Process 2: 49011 train rows, 12253 test rows
  Process 3: 49011 train rows, 12252 test rows
Training class distribution:
  non-skin: ...
  skin: ...
Test class distribution:
  non-skin: ...
  skin: ...
Tree configuration:
  MAX_DEPTH: 5
  NUM_THRESHOLDS: 20
Depth 0 root node: feature B <= ...
Depth 1 left node: feature G <= ...
Depth 1 right node: feature R <= ...
Test accuracy: ... %
Execution time (training + prediction): ... seconds
```

## Why MPI?

Decision Tree training requires evaluating candidate splits at each tree node. In this implementation, each MPI process evaluates split statistics on its own local training partition. These local statistics are combined with `MPI_Allreduce`, allowing the final split decision to reflect the full training set while distributing the computation across multiple processes.

## Performance Analysis

Benchmarks were collected on Windows with MS-MPI using the full Skin Segmentation dataset. The model is trained on the 80% training split and evaluated on the held-out 20% test split. The reported time is training plus test-set prediction time, excluding dataset file I/O and initial scatter. Test accuracy stayed constant at 98.46% for all process counts because all ranks build the same global tree from reduced split statistics.

| Processes | Execution Time (seconds) | Test Accuracy | Speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 0.390299 | 98.46% | 1.0000 | 1.0000 |
| 2 | 0.219795 | 98.46% | 1.7757 | 0.8879 |
| 4 | 0.183038 | 98.46% | 2.1323 | 0.5331 |
| 8 | 0.117396 | 98.46% | 3.3246 | 0.4156 |

Speedup:

```text
Speedup = T1 / Tp
```

Efficiency:

```text
Efficiency = Speedup / Number of Processes
```

## Performance Graphs

![Speedup Graph](images/speedup.png)

![Efficiency Graph](images/efficiency.png)

## Performance Interpretation

The Skin Segmentation dataset is much larger than the Wine Quality dataset, so each rank receives more local work. Larger local partitions can make MPI speedup and efficiency more meaningful because the cost of split evaluation dominates a larger share of the total runtime. The speedup is not linear because each tree node requires synchronization through collective reductions.

Expected behavior:

- 2 and 4 processes should usually improve runtime compared with 1 process.
- Efficiency may drop as process count increases because every tree node requires global reductions.
- 8 processes can still help, but communication overhead and load imbalance become more visible.
- `MPI_Scatterv` handles uneven train and test row counts, so process counts that do not divide the split sizes exactly still work correctly.

## Limitations

- The tree uses a fixed number of candidate thresholds instead of sorting all unique feature values.
- The implementation uses a deterministic interleaved 80/20 hold-out split rather than randomized cross-validation.
- There is no pruning beyond `MAX_DEPTH`, pure-node stopping, and minimum gain stopping.
- The dataset is read by rank 0 before distribution, so file I/O itself is not parallel.
- Feature count is fixed to the Skin Segmentation dataset columns `B`, `G`, and `R`.
