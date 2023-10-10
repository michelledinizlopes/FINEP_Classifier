from classifier.dataset_setup import build_dataset, join_jpg_files

file_pairs = join_jpg_files(
    root_dir=(
        "/home/andre/gitworkspace/ENACOM/FINEP/DATASETS/"
        "splitted_classifier_3/test"
    ),
    cut="axial",
)
trainImages, testImages, trainMasks, testMasks = build_dataset(
    file_pairs=file_pairs,
    test_split=0.3,
)

print(testImages)
