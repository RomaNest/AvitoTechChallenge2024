import gc
import numpy as np
import pandas as pd
import hashlib
import time
import sys
import itertools
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

sys.path.append('/home/r.nesterov/x-regressor/')

from collections import OrderedDict
from functools import partial
from sandbox.sandbox import custom_ffm
import pickle
from concurrent.futures import ThreadPoolExecutor


def reduce_mem_usage(df, int_cast=False, obj_to_category=False, subset=None):
    start_mem = df.memory_usage().sum() / 1024 ** 2;
    gc.collect()
    print('Memory usage of dataframe is {:.2f} MB'.format(start_mem))

    cols = subset if subset is not None else df.columns.tolist()

    for col in cols:
        col_type = df[col].dtype

        if col_type != object and col_type.name != 'category' and 'datetime' not in col_type.name:
            c_min = df[col].min()
            c_max = df[col].max()

            # test if column can be converted to an integer
            treat_as_int = str(col_type)[:3] == 'int'
            if int_cast and not treat_as_int:
                treat_as_int = check_if_integer(df[col])

            if treat_as_int:
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.uint8).min and c_max < np.iinfo(np.uint8).max:
                    df[col] = df[col].astype(np.uint8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.uint16).min and c_max < np.iinfo(np.uint16).max:
                    df[col] = df[col].astype(np.uint16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.uint32).min and c_max < np.iinfo(np.uint32).max:
                    df[col] = df[col].astype(np.uint32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
                elif c_min > np.iinfo(np.uint64).min and c_max < np.iinfo(np.uint64).max:
                    df[col] = df[col].astype(np.uint64)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif 'datetime' not in col_type.name and obj_to_category:
            df[col] = df[col].astype('category')
    gc.collect()
    end_mem = df.memory_usage().sum() / 1024 ** 2
    print('Memory usage after optimization is: {:.3f} MB'.format(end_mem))
    print('Decreased by {:.1f}%'.format(100 * (start_mem - end_mem) / start_mem))

    return df

def prepare_campaign_clusters(df, threshold=1.4): 
    # during EDA I found some similar campaings so I clustered them by cost, budget, location and category
    groups = df.groupby(['location_id', 'logcat_id'])

    clusters = []
    cluster_id_counter = 0

    for (location_id, logcat_id), group in groups:
        campaigns = group[['adv_campaign_id', 'goal_cost', 'goal_budget']].reset_index(drop=True)
        campaigns = campaigns.sort_values(by=['goal_cost', 'goal_budget']).reset_index(drop=True)
        current_cluster = {
            'cluster_id': cluster_id_counter,
            'campaign_ids': [campaigns.loc[0, 'adv_campaign_id']],
            'min_cost': campaigns.loc[0, 'goal_cost'],
            'max_cost': campaigns.loc[0, 'goal_cost'],
            'min_budget': campaigns.loc[0, 'goal_budget'],
            'max_budget': campaigns.loc[0, 'goal_budget']
        }
        cluster_id_counter += 1
        for idx in range(1, len(campaigns)):
            campaign_id = campaigns.loc[idx, 'adv_campaign_id']
            cost = campaigns.loc[idx, 'goal_cost']
            budget = campaigns.loc[idx, 'goal_budget']
            new_min_cost = min(current_cluster['min_cost'], cost)
            new_max_cost = max(current_cluster['max_cost'], cost)
            new_min_budget = min(current_cluster['min_budget'], budget)
            new_max_budget = max(current_cluster['max_budget'], budget)
            cost_ratio = new_max_cost / new_min_cost
            budget_ratio = new_max_budget / new_min_budget
            if cost_ratio <= threshold and budget_ratio <= threshold:
                current_cluster['campaign_ids'].append(campaign_id)
                current_cluster['min_cost'] = new_min_cost
                current_cluster['max_cost'] = new_max_cost
                current_cluster['min_budget'] = new_min_budget
                current_cluster['max_budget'] = new_max_budget
            else:
                for cid in current_cluster['campaign_ids']:
                    clusters.append({
                        'adv_campaign_id': cid,
                        'location_id': location_id,
                        'logcat_id': logcat_id,
                        'cluster_id': current_cluster['cluster_id']
                    })
                current_cluster = {
                    'cluster_id': cluster_id_counter,
                    'campaign_ids': [campaign_id],
                    'min_cost': cost,
                    'max_cost': cost,
                    'min_budget': budget,
                    'max_budget': budget
                }
                cluster_id_counter += 1
        for cid in current_cluster['campaign_ids']:
            clusters.append({
                'adv_campaign_id': cid,
                'location_id': location_id,
                'logcat_id': logcat_id,
                'cluster_id': current_cluster['cluster_id']
            })

    clusters_df = pd.DataFrame(clusters)

    df = df.merge(clusters_df, on=['adv_campaign_id', 'location_id', 'logcat_id'], how='left')
    return df

def _hash_campaigns_as_int(campaigns):
    if not campaigns or len(campaigns) == 0:
        return None  # Handle empty lists
    campaigns_str = ",".join(map(str, campaigns))
    hash_value = int(hashlib.md5(campaigns_str.encode()).hexdigest(), 16)  # Convert hash to integer
    return hash_value % (10**6)  # Reduce cardinality

def create_features(train, 
                    test,
                    add_bag_hash=True,
                    add_counters=True,
                    add_lifetime=True,
                    add_ctrs=True):
    df = pd.concat([train, test])
    df = reduce_mem_usage(df)
    
    if add_bag_hash: # store clicked campaings history for user as a set and apply hash 
        clicked_df = df[df["target"] == 1].copy()
        clicked_df = clicked_df.sort_values(by=["user_id", "day", "adv_campaign_id"])
        clicked_campaigns = clicked_df.groupby(["user_id", "day"])["adv_campaign_id"].agg(list).reset_index()
        user_day_pairs = df[["user_id", "day"]].drop_duplicates().sort_values(by=["user_id", "day"])
        clicked_campaigns = user_day_pairs.merge(clicked_campaigns, on=["user_id", "day"], how="left")
        clicked_campaigns["adv_campaign_id"] = clicked_campaigns["adv_campaign_id"].apply(lambda x: x if isinstance(x, list) else [])

        clicked_campaigns["cumulative_campaigns"] = (
            clicked_campaigns.groupby("user_id")["adv_campaign_id"].transform(lambda x: x.cumsum())
        )

        clicked_campaigns["previous_campaigns"] = clicked_campaigns.groupby("user_id")["cumulative_campaigns"].shift(1)

        first_click_day = clicked_df.groupby("user_id")["day"].min().reset_index()
        first_click_day.columns = ["user_id", "first_click_day"]

        clicked_campaigns = clicked_campaigns.merge(first_click_day, on="user_id", how="left")

        clicked_campaigns.loc[clicked_campaigns["day"] < clicked_campaigns["first_click_day"], "previous_campaigns"] = None

        clicked_campaigns["previous_campaigns"] = clicked_campaigns["previous_campaigns"].apply(
            lambda x: sorted(x) if isinstance(x, list) else []
        )

        clicked_campaigns["hashed_previous_campaigns"] = clicked_campaigns["previous_campaigns"].apply(
            lambda x: _hash_campaigns_as_int(x) if isinstance(x, list) else None
        )
        clicked_campaigns["hashed_previous_campaigns"] = clicked_campaigns["hashed_previous_campaigns"].fillna(0)
        clicked_campaigns["hashed_previous_campaigns"] = clicked_campaigns["hashed_previous_campaigns"].astype(int)

        df = df.merge(
            clicked_campaigns[["user_id", "day", "hashed_previous_campaigns"]],
            on=["user_id", "day"],
            how="left"
        )
        print('add_bag_hash done')
        

    if add_counters:
        df = df.sort_values(by=['user_id', 'adv_campaign_id', 'day'])

        df['user_campaign_day_count'] = df.groupby(['user_id', 'adv_campaign_id', 'day'])['adv_campaign_id'].transform('count')
        df['user_day_count'] = df.groupby(['user_id', 'day'])['user_id'].transform('count')

        grouped = df.groupby(['user_id', 'adv_campaign_id', 'day'], as_index=False)['target'].agg(target='sum', user_campaign_day_count='size')

        user_campaign_days = df[df['target']==1].groupby(['user_id', 'adv_campaign_id'])['day'].unique().reset_index()

        all_combinations = []
        for _, row in tqdm(user_campaign_days.iterrows(), total=len(user_campaign_days), desc="Generating combinations"):
            user_id = row['user_id']
            adv_campaign_id = row['adv_campaign_id']
            days = row['day']

            combinations = list(itertools.product([user_id], [adv_campaign_id], days))
            all_combinations.extend(combinations)

        all_days = pd.DataFrame(all_combinations, columns=['user_id', 'adv_campaign_id', 'day'])
        df_full = pd.merge(all_days, grouped, on=['user_id', 'adv_campaign_id', 'day'], how='left').fillna(0)

        pivot_counts = df_full.pivot(index='day', columns=['user_id', 'adv_campaign_id'], values='user_campaign_day_count').fillna(0)
        pivot_clicks = df_full.pivot(index='day', columns=['user_id', 'adv_campaign_id'], values='target').fillna(0)

        rolling_counts = pivot_counts.shift(1).rolling(8, min_periods=1).sum().fillna(0)
        rolling_weighted_clicks = (pivot_clicks.shift(1) * pivot_counts.shift(1)).rolling(8, min_periods=1).sum().fillna(0)
        rolling_weighted_impressions = pivot_counts.shift(1).rolling(8, min_periods=1).sum().fillna(0)

        rolling_means = (rolling_weighted_clicks / rolling_weighted_impressions).fillna(0)

        user_campaign_counts = rolling_counts.reset_index().melt(
            id_vars='day', var_name=['user_id', 'adv_campaign_id'], value_name='user_campaign_prev_week_count'
        )
        user_campaign_means = rolling_means.reset_index().melt(
            id_vars='day', var_name=['user_id', 'adv_campaign_id'], value_name='user_campaign_prev_week_mean'
        )

        df = df.merge(user_campaign_counts, on=['user_id', 'adv_campaign_id', 'day'], how='left')
        df = df.merge(user_campaign_means, on=['user_id', 'adv_campaign_id', 'day'], how='left')

        print('add_counters done')
    
    if add_lifetime:
        first_user_day = df.groupby('user_id')['day'].transform('min')
        df['user_lifetime'] = df['day'] - first_user_day

        first_campaign_day = df.groupby('adv_campaign_id')['day'].transform('min')
        df['campaign_lifetime'] = df['day'] - first_campaign_day
        
        df['days_before_end_campaign'] = df['end_day'] - df['day']
        df['campaign_lifetime_ratio'] = df['campaign_lifetime'] / (df['end_day'] - first_campaign_day)
        df = df.drop('end_day', axis=1)
        print('lifetime done')
            
    if add_ctrs: # add rolling ctrs for slices in group_config 
        df = df.sort_values(by=['day', 'user_id', 'cluster_id', 'adv_campaign_id', 'platform_id', 'adv_creative_id', 'banner_code', 'is_main'])

        group_configs = {
            'all': ['cluster_id', 'platform_id', 'adv_creative_id', 'banner_code', 'is_main'],
            'cluster_creative': ['cluster_id', 'adv_creative_id'],
            'creative': ['adv_creative_id'],
            'campaign': ['adv_campaign_id'],
            'creative_platform': ['platform_id', 'adv_creative_id'],
            'campaign_banner_code': ['cluster_id', 'banner_code'],
            'platforms': ['platform_id', 'banner_code', 'is_main'],
            'user': ['user_id'],
            'user_creative': ['user_id', 'adv_creative_id'],
            'user_cluster': ['user_id', 'cluster_id'],
            'user_platform': ['user_id', 'platform_id', 'banner_code'],
            'user_category': ['user_id', 'logcat_id']
        }

        for group_name, group_fields in group_configs.items():
            daily_stats = df.groupby(group_fields + ['day'])['target'].agg(clicks='sum', impressions='size').reset_index()
            daily_stats = daily_stats.sort_values(by=group_fields + ['day'])
            daily_stats['cumulative_clicks_temp'] = daily_stats.groupby(group_fields)['clicks'].cumsum()
            daily_stats[f'cumulative_clicks_{group_name}'] = daily_stats.groupby(group_fields)['cumulative_clicks_temp'].shift(1)

            daily_stats['cumulative_impressions_temp'] = daily_stats.groupby(group_fields)['impressions'].cumsum()
            daily_stats[f'cumulative_impressions_{group_name}'] = daily_stats.groupby(group_fields)['cumulative_impressions_temp'].shift(1)
            daily_stats[f'ctr_all_time_{group_name}'] = (
                daily_stats[f'cumulative_clicks_{group_name}'] / daily_stats[f'cumulative_impressions_{group_name}']
            ).fillna(0)

            daily_stats[f'ctr_yesterday_{group_name}'] = (
                daily_stats.groupby(group_fields)['clicks'].shift(1) /
                daily_stats.groupby(group_fields)['impressions'].shift(1)
            ).fillna(0)
            
            daily_stats['rolling_clicks_7d_tmp'] = (
                daily_stats.groupby(group_fields)['clicks'].rolling(7, min_periods=1).sum().reset_index(drop=True)
            )
            daily_stats['rolling_clicks_7d'] = daily_stats.groupby(group_fields)['rolling_clicks_7d_tmp'].shift(1)
            daily_stats['rolling_impressions_7d_tmp'] = (
                daily_stats.groupby(group_fields)['impressions'].rolling(7, min_periods=1).sum().reset_index(drop=True)
            )
            daily_stats['rolling_impressions_7d'] = daily_stats.groupby(group_fields)['rolling_impressions_7d_tmp'].shift(1)
            
            daily_stats[f'ctr_past_week_{group_name}'] = (
                daily_stats['rolling_clicks_7d'] / daily_stats['rolling_impressions_7d']
            ).fillna(0)
            
            if group_name in ['campaign', 'creative', 'user', 'user_creative', 'user_cluster']:
                df = df.merge(
                daily_stats[group_fields + ['day', f'ctr_yesterday_{group_name}', f'ctr_all_time_{group_name}', 
                                            f'ctr_past_week_{group_name}',
                                            f'cumulative_clicks_{group_name}', f'cumulative_impressions_{group_name}']],
                on=group_fields + ['day'],
                how='left'
            )
            else:
                df = df.merge(
                    daily_stats[group_fields + ['day', f'ctr_yesterday_{group_name}', f'ctr_all_time_{group_name}',
                                               f'ctr_past_week_{group_name}']],
                    on=group_fields + ['day'],
                    how='left'
                )

            print(f'   {group_name} ctr calculated')
        print('add_ctrs done')
    
    df = reduce_mem_usage(df)
    return df[df['day'] < 23], df[df['day']==23]

def average_user_roc_auc_score(preds, true_labels, user_ids):
    df = pd.DataFrame({
        'user_id': user_ids,
        'true_label': true_labels,
        'prediction': preds
    })
    
    user_auc_scores = []
    
    for user_id, group in tqdm(df.groupby('user_id'), desc="Calculating ROC AUC for each user"):
        if group['true_label'].nunique() > 1:
            user_auc = roc_auc_score(group['true_label'], group['prediction'])
            user_auc_scores.append(user_auc)
    
    avg_auc = np.mean(user_auc_scores) if user_auc_scores else 0.0
    return avg_auc


def ffm_fit_adagrad(X_train, y_train, field_dims, num_fields, fit_settings, 
                    X_train_continues=None, calc_learning_curve=False, w_init=None, sample_weight=None):
    y_train = np.where(y_train > 0, 1.0, -1.0)
    vocab_size_linear = np.sum(field_dims)
    vocab_size_ffm = np.sum(field_dims[:num_fields])

    lr = fit_settings['lr']
    embed_dim = fit_settings['k']
    num_epochs = fit_settings['epoch']
    reg_lambda = fit_settings['lambda']
    init_scale = fit_settings['init']
    num_threads = fit_settings.get('nthread', 1)
    train_data_permutation = fit_settings.get('train_data_permutation', True)

    b, w, v = custom_ffm.ffm_init(vocab_size_linear, vocab_size_ffm, num_fields, embed_dim, init_scale)
    b_g, w_g, v_g = np.ones_like(b), np.ones_like(w), np.ones_like(v)

    if w_init is not None:
        b, w, v = custom_ffm.convert_dict_to_vectors(w_init, w, v, None, None, num_fields)

    def get_train_batches(x, y, sample_weight, x_continues=None, train_data_permutation=True):
        batch_size = int(np.ceil(x.shape[0] / num_threads))
        
        train_indexes = np.arange(x.shape[0])
        if train_data_permutation:
            train_indexes = np.random.permutation(x.shape[0])

        if x_continues is None:
            x_continues = np.ones(x.shape[0]).reshape(-1, 1)

        if sample_weight is None:
            sample_weight = np.ones_like(y)

        batches = []
        for k in range(num_threads):
            batch_indexes = train_indexes[k * batch_size:(k + 1) * batch_size]
            batches.append((batch_indexes, b, w, v, b_g, w_g, v_g, x, y, num_fields, lr,
                            reg_lambda, sample_weight, x_continues, 0, None, 1))
        return batches, batch_size

    for epoch in range(1, num_epochs + 1):
        train_batches, train_batch_size = get_train_batches(X_train.values, y_train, sample_weight, X_train_continues)

        t_start_train = time.time()
        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(custom_ffm.ffm_adagrad_update, *batch) for batch in train_batches]
            train_loss = np.mean([f.result() / train_batch_size for f in futures])
        t_end_train = time.time()

        print(f"Epoch {epoch:3d}, Loss: {train_loss:.6f}, Time: {t_end_train - t_start_train:.3f}s")

    return b, w, v