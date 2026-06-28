import argparse
import utils.model_monitor as mm


def main(predictions_path, labels_path, model_card, out_dir, report_dir, snapshot_date):
    report = mm.make_monitoring_store(
        predictions_path, labels_path, model_card, out_dir, report_dir,
        snapshot_date=snapshot_date)

    scope = snapshot_date if snapshot_date else 'all snapshot dates'
    print(f'monitored {len(report)} months  ({scope})')
    print('\nsnapshot_date   n_scored  roc_auc  psi    stability')
    for _, r in report.iterrows():
        auc = '   nan' if r['roc_auc'] is None else f"{r['roc_auc']:.3f}"
        print(f"{str(r['snapshot_date']):<14} {r['n_scored']:>7}  {auc}   {r['psi']:.3f}  {r['stability_flag']}")
    print(f'\nmonitoring written to: {out_dir}')
    print(f'summary and plots written to: {report_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions-path', type=str, default='datamart/gold/model_predictions')
    parser.add_argument('--labels-path', type=str, default='datamart/gold/labels')
    parser.add_argument('--model-card', type=str, default='model_bank/model_card.json')
    parser.add_argument('--out-dir', type=str, default='datamart/gold/model_monitoring')
    parser.add_argument('--report-dir', type=str, default='model_bank')
    parser.add_argument('--snapshot-date', type=str, default=None)
    args = parser.parse_args()

    main(args.predictions_path, args.labels_path, args.model_card, args.out_dir,
         args.report_dir, args.snapshot_date)
