import argparse
import utils.model_train as mt


def main(features_path, labels_path, out_dir, cutoff, cv):
    df = mt.load_training_data(features_path, labels_path)
    train_df, test_df, cutoff = mt.split_out_of_time(df, cutoff=cutoff)

    print(f'train: {len(train_df)} rows  |  test (>= {cutoff}): {len(test_df)} rows')
    print(f'positive rate  train={train_df[mt.LABEL].mean():.3f}  test={test_df[mt.LABEL].mean():.3f}')

    results, best = mt.train_and_select(train_df, test_df, cutoff, out_dir, cv=cv)

    print('\nmodel                roc_auc  pr_auc   f1')
    for name, m in results.items():
        print(f"{name:<20} {m['roc_auc']:.3f}    {m['pr_auc']:.3f}    {m['f1']:.3f}")
    print(f'\nbest model: {best}  ->  {out_dir}/best_model.pkl')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features-path', type=str, default='datamart/gold/features')
    parser.add_argument('--labels-path', type=str, default='datamart/gold/labels')
    parser.add_argument('--out-dir', type=str, default='model_bank')
    parser.add_argument('--oot-cutoff', type=str, default=None)
    parser.add_argument('--cv', type=int, default=3, help='cross-validation folds for the hyperparameter search')
    args = parser.parse_args()

    main(args.features_path, args.labels_path, args.out_dir, args.oot_cutoff, args.cv)
