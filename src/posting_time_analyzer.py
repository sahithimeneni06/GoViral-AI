import pandas as pd


class PostingTimeAnalyzer:

    def __init__(self):
        pass

    def recommend_posting_time(self,df: pd.DataFrame,content_category=None,media_type=None) -> dict:

        filtered_df = df.copy()

        if content_category is not None:
            filtered_df = filtered_df[
                filtered_df["content_category"] == content_category
            ]

        if media_type is not None:
            filtered_df = filtered_df[
                filtered_df["media_type"] == media_type
            ]

        if len(filtered_df) == 0:
            filtered_df = df.copy()

        best_hour = (
            filtered_df.groupby("post_hour")["engagement_rate"]
            .mean()
            .idxmax()
        )

        best_day = (
            filtered_df.groupby("day_of_week")["engagement_rate"]
            .mean()
            .idxmax()
        )

        avg_engagement = (
            filtered_df["engagement_rate"]
            .mean()
        )
        
        return {
            "best_hour": int(best_hour),
            "best_day": str(best_day),
            "expected_engagement": round(
                avg_engagement,
                4
            )
        }