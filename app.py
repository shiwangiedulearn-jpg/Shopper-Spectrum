
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide"
)

# =====================================================
# LOAD SAVED MODELS
# =====================================================

@st.cache_resource
def load_models():

    kmeans = joblib.load("kmeans.pkl")
    scaler = joblib.load("scaler.pkl")

    recommendation_model = joblib.load(
        "recommendation_model.pkl"
    )

    product_names = joblib.load(
        "product_names.pkl"
    )

    product_sparse = joblib.load(
        "product_sparse.pkl"
    )

    return (
        kmeans,
        scaler,
        recommendation_model,
        product_names,
        product_sparse
    )


try:
    (
        kmeans,
        scaler,
        recommendation_model,
        product_names,
        product_sparse
    ) = load_models()

except Exception as e:
    st.error(f"Unable to load saved models: {e}")
    st.stop()


# =====================================================
# CUSTOMER SEGMENT INFORMATION
# =====================================================

segment_info = {

    0: {
        "name": "Recent / New Customers",
        "description": (
            "Customers who purchased recently but have "
            "relatively low purchase frequency and spending."
        ),
        "strategy": (
            "Encourage repeat purchases through personalized "
            "offers and product promotions."
        ),
        "icon": "🆕"
    },

    1: {
        "name": "At-Risk / Inactive Customers",
        "description": (
            "Customers who have not purchased for a long time "
            "and have relatively low spending."
        ),
        "strategy": (
            "Use re-engagement campaigns, discounts and "
            "win-back offers."
        ),
        "icon": "⚠️"
    },

    2: {
        "name": "High-Value Loyal Customers",
        "description": (
            "Customers with high purchase frequency, high "
            "spending and recent activity."
        ),
        "strategy": (
            "Offer VIP rewards, loyalty benefits and exclusive deals."
        ),
        "icon": "💎"
    },

    3: {
        "name": "Potential Loyal Customers",
        "description": (
            "Customers with moderate purchase frequency "
            "and spending."
        ),
        "strategy": (
            "Encourage more frequent purchases through loyalty "
            "programs and personalized recommendations."
        ),
        "icon": "⭐"
    }
}


# =====================================================
# APPLICATION HEADER
# =====================================================

st.title("🛍️ Shopper Spectrum")

st.subheader(
    "Customer Segmentation and Product Recommendation System"
)

st.write(
    """
    An intelligent e-commerce analytics application that
    identifies customer segments and recommends similar
    products using Machine Learning.
    """
)

st.divider()


# =====================================================
# NAVIGATION TABS
# =====================================================

tab1, tab2 = st.tabs([
    "👥 Customer Segmentation",
    "🛒 Product Recommendations"
])


# =====================================================
# TAB 1: CUSTOMER SEGMENTATION
# =====================================================

with tab1:

    st.header("Customer Segmentation")

    st.write(
        "Enter customer purchasing information to identify "
        "their customer segment."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        recency = st.number_input(
            "Recency (Days)",
            min_value=0,
            value=30,
            step=1,
            help="Days since the customer's last purchase."
        )

    with col2:

        frequency = st.number_input(
            "Frequency (Orders)",
            min_value=1,
            value=5,
            step=1,
            help="Total number of unique orders placed."
        )

    with col3:

        monetary = st.number_input(
            "Monetary (Total Spending)",
            min_value=0.01,
            value=1000.0,
            step=100.0,
            help="Total amount spent by the customer."
        )

    if st.button(
        "Predict Customer Segment",
        type="primary",
        use_container_width=True
    ):

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[recency, frequency, monetary]],
            columns=[
                "Recency",
                "Frequency",
                "Monetary"
            ]
        )

        # Apply log transformation
        input_log = np.log1p(input_data)

        # Apply saved scaler
        input_scaled = scaler.transform(input_log)

        # Predict cluster
        cluster = int(
            kmeans.predict(input_scaled)[0]
        )

        # Get segment information
        segment = segment_info[cluster]

        st.divider()

        st.success(
            "Customer segment predicted successfully!"
        )

        st.subheader(
            f"{segment['icon']} {segment['name']}"
        )

        st.write(segment["description"])

        st.markdown(
            "### Recommended Business Strategy"
        )

        st.info(segment["strategy"])

        st.markdown("### Customer RFM Profile")

        result_df = pd.DataFrame({
            "Metric": [
                "Recency",
                "Frequency",
                "Monetary"
            ],

            "Value": [
                f"{recency} days",
                f"{frequency} orders",
                f"₹{monetary:,.2f}"
            ]
        })

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Predicted Cluster ID: {cluster}"
        )


# =====================================================
# TAB 2: PRODUCT RECOMMENDATION SYSTEM
# =====================================================

with tab2:

    st.header("Product Recommendation System")

    st.write(
        """
        Select a product to discover five similar products
        based on customer purchasing patterns.
        """
    )

    selected_product = st.selectbox(
        "Choose a Product",
        options=sorted(product_names),
        index=None,
        placeholder="Search or select a product..."
    )

    if st.button(
        "Get Recommendations",
        type="primary",
        use_container_width=True
    ):

        if selected_product is None:

            st.warning(
                "Please select a product first."
            )

        else:

            try:

                # Find product index
                product_index = product_names.index(
                    selected_product
                )

                # Find nearest products
                distances, indices = (
                    recommendation_model.kneighbors(
                        product_sparse[product_index],
                        n_neighbors=6
                    )
                )

                recommendations = []

                for distance, index in zip(
                    distances.flatten(),
                    indices.flatten()
                ):

                    recommended_product = product_names[index]

                    # Exclude selected product
                    if recommended_product == selected_product:
                        continue

                    similarity = float(1 - distance)

                    recommendations.append({
                        "Product": recommended_product,
                        "Similarity": similarity
                    })

                st.divider()

                st.subheader("Selected Product")

                st.info(selected_product)

                st.subheader(
                    "Top 5 Recommended Products"
                )

                if recommendations:

                    recommendation_df = pd.DataFrame(
                        recommendations[:5]
                    )

                    recommendation_df["Similarity"] = (
                        recommendation_df["Similarity"] * 100
                    ).round(2).astype(str) + "%"

                    recommendation_df.index = range(
                        1,
                        len(recommendation_df) + 1
                    )

                    recommendation_df.index.name = "Rank"

                    st.dataframe(
                        recommendation_df,
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "No similar products found."
                    )

            except Exception as e:

                st.error(
                    f"Unable to generate recommendations: {e}"
                )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        <h4>Shopper Spectrum</h4>
        <p>
            Powered by Machine Learning |
            KMeans Clustering |
            Item-Based Collaborative Filtering
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
