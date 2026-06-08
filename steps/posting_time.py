from zenml import step

@step
def posting_time_analysis(df):

    hourly_data = (
        df.groupby('post_hour')['engagement_rate']
        .mean()
        .reset_index()
    )

    best_hour = hourly_data.sort_values(
        by='engagement_rate',
        ascending=False
    ).iloc[0]['post_hour']

    day_data = (
        df.groupby('day_of_week')['engagement_rate']
        .mean()
        .reset_index()
    )

    best_day = day_data.sort_values(
        by='engagement_rate',
        ascending=False
    ).iloc[0]['day_of_week']

    return {
        "best_hour": int(best_hour),
        "best_day": str(best_day)
    }