import argparse
import utils.model_predict as mp


def main(features_path, model_path, model_card, out_dir, threshold, snapshot_date):
    preds = mp.make_prediction_store(
        features_path, model_path, out_dir, model_card,
        threshold=threshold, snapshot_date=snapshot_date)

    scope = snapshot_date if snapshot_date else 'all snapshot dates'
    print(f'scored {len(preds)} rows  ({scope})')
    print(f"model: {preds['model_name'].iloc[0]}  version: {preds['model_version'].iloc[0]}")
    print(f"predicted positive rate (>= {threshold}): {preds['prediction_label'].mean():.3f}")
    print(f'predictions written to: {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features-path', type=str, default='datamart/gold/features')
    parser.add_argument('--model-path', type=str, default='model_bank/best_model.pkl')
    parser.add_argument('--model-card', type=str, default='model_bank/model_card.json')
    parser.add_argument('--out-dir', type=str, default='datamart/gold/model_predictions')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--snapshot-date', type=str, default=None)
    args = parser.parse_args()

    main(args.features_path, args.model_path, args.model_card, args.out_dir,
         args.threshold, args.snapshot_date)
