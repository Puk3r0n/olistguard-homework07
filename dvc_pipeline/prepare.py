from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml


def build_orders():
    with ZipFile('raw/olist.zip') as archive:
        def read(name):
            with archive.open(f'olist_{name}_dataset.csv') as source:
                return pd.read_csv(source)

        orders = read('orders').merge(read('customers'), on='customer_id', validate='many_to_one')
        items = read('order_items').groupby('order_id').agg(
            total_items_count=('order_item_id', 'size'),
            total_products_price=('price', 'sum'),
            total_freight_value=('freight_value', 'sum'),
        )
        payments = read('order_payments')
        for method in ('credit_card', 'voucher', 'boleto'):
            payments[f'has_{method}'] = payments['payment_type'].eq(method)
        payments = payments.groupby('order_id').agg(
            total_payment_value=('payment_value', 'sum'),
            max_installments=('payment_installments', 'max'),
            payment_sequential_count=('payment_sequential', 'size'),
            has_credit_card=('has_credit_card', 'max'),
            has_voucher=('has_voucher', 'max'),
            has_boleto=('has_boleto', 'max'),
        )
    orders = orders.join(items, on='order_id').join(payments, on='order_id')
    cols = [*items.columns, *payments.columns]
    orders[cols] = orders[cols].astype('float64').fillna(0)
    orders['freight_ratio'] = orders['total_freight_value'] / orders['total_products_price'].clip(lower=1)
    orders['event_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp'], utc=True)
    orders['order_hour'] = orders['event_timestamp'].dt.hour
    orders['order_dayofweek'] = orders['event_timestamp'].dt.dayofweek
    orders['is_fraud'] = orders['order_status'].isin(['canceled', 'unavailable']).astype(int)
    return orders.rename(columns={'customer_id': 'order_customer_id', 'customer_unique_id': 'customer_id'})


def add_history(orders):
    orders = orders.sort_values(['customer_id', 'event_timestamp', 'order_id']).reset_index(drop=True)
    grouped = orders.groupby('customer_id', sort=False)
    counts = grouped.cumcount() + 1
    recent = (grouped.rolling('7D', on='event_timestamp')['total_payment_value'].count().to_numpy())
    history = orders[['customer_id', 'event_timestamp']].assign(
        prior_orders_last_7d=recent.astype('int64'),
        avg_payment_value=(grouped['total_payment_value'].cumsum() / counts).astype('float32'),
        max_installments_hist=grouped['max_installments'].cummax().astype('int64'),
        credit_card_ratio=(grouped['has_credit_card'].cumsum() / counts).astype('float32'),
    )
    orders['prior_orders_last_7d'] = recent.astype('int64') - 1
    for name in ('avg_payment_value', 'max_installments_hist', 'credit_card_ratio'):
        orders[name] = history.groupby('customer_id', sort=False)[name].shift().fillna(0)
    history['created_timestamp'] = history['event_timestamp']
    return orders, history


def main():
    config = yaml.safe_load(Path('params.yaml').read_text())['split']
    orders, history = add_history(build_orders())
    train = orders['event_timestamp'] < pd.Timestamp(config['test_cutoff_date'], tz='UTC')
    Path('data').mkdir(exist_ok=True)
    orders.loc[train].sample(frac=1, random_state=config['random_seed']).to_parquet('data/train_fraud.parquet', index=False)
    orders.loc[~train].to_parquet('data/test_fraud.parquet', index=False)
    history.to_parquet('data/customer_features.parquet', index=False)


if __name__ == '__main__':
    main()
