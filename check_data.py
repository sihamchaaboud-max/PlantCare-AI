from data import get_datasets

train_ds, val_ds, test_ds, class_names = get_datasets()
for imgs, lbls in train_ds.take(1):
    print("shape :", imgs.shape, "| min/max :", imgs.numpy().min(), imgs.numpy().max())
    print("exemples :", [class_names[i] for i in lbls.numpy()[:4]])