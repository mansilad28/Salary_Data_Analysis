
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("All Libraries Imported Successfully!")

#Load Dataset

df = pd.read_csv("Salary_Dataset_DSL.csv")

print("Dataset Loaded Successfully!")

#Dataset Understanding

# 1. Check first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# 2. Check last 5 rows
print("\nLast 5 Rows:")
print(df.tail())

# 3. Check total rows and columns
print("\nDataset Shape:")
print(df.shape)

# 4. Check column names
print("\nColumn Names:")
print(df.columns)

# 5. Check data types and null values
print("\nDataset Information:")
df.info()

# 6. Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# 7. All columns summary
print("\nComplete Summary:")
print(df.describe(include='all'))


# ==========================================
# STEP 4: DATA CLEANING
# ==========================================

# 1. Check Missing Values
print("\n1. Missing Values:")
print(df.isnull().sum())


# 2. Check Missing Values Percentage
print("\n2. Missing Values Percentage:")
missing_percentage = (df.isnull().sum() / len(df)) * 100
print(missing_percentage)


# 3. Check Duplicate Records
print("\n3. Total Duplicate Records:")
print(df.duplicated().sum())


# 4. Remove Duplicate Records
df = df.drop_duplicates()

print("\nDuplicate Records Removed Successfully!")


# 5. Check Data Types
print("\n5. Data Types:")
print(df.dtypes)


# 6. Handle Missing Values
df['Company Name'] = df['Company Name'].fillna('Unknown')

print("\nMissing Values Handled Successfully!")


# 7. Check Missing Values After Cleaning
print("\n7. Missing Values After Cleaning:")
print(df.isnull().sum())


# 8. Check Final Dataset Shape
print("\n8. Final Dataset Shape:")
print(df.shape)


# 9. Display Cleaned Dataset
print("\n9. Cleaned Dataset:")
print(df.head())


print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")



# ==========================================
# STEP 5: OUTLIER DETECTION USING IQR
# ==========================================

# 1. Calculate Q1 and Q3
Q1 = df['Salary'].quantile(0.25)
Q3 = df['Salary'].quantile(0.75)

print("\nQ1 (25th Percentile):", Q1)
print("Q3 (75th Percentile):", Q3)


# 2. Calculate IQR
IQR = Q3 - Q1

print("\nInterquartile Range:", IQR)


# 3. Calculate Lower and Upper Limits
lower_limit = Q1 - (1.5 * IQR)
upper_limit = Q3 + (1.5 * IQR)

print("\nLower Limit:", lower_limit)
print("Upper Limit:", upper_limit)


# 4. Identify Outliers
outliers = df[
    (df['Salary'] < lower_limit) |
    (df['Salary'] > upper_limit)
]

print("\nTotal Outliers:", len(outliers))


# 5. Display Outlier Records
print("\nOutlier Records:")
print(outliers[['Company Name', 'Job Title', 'Salary']])


# 6. Create Dataset Without Outliers
df_no_outliers = df[
    (df['Salary'] >= lower_limit) &
    (df['Salary'] <= upper_limit)
].copy()

print("\nOriginal Dataset Rows:", len(df))
print("Dataset After Outlier Filtering:", len(df_no_outliers))


# 7. Visualize Outliers Using Boxplot
plt.figure(figsize=(10, 5))

sns.boxplot(x=df['Salary'])

plt.title("Salary Outlier Detection")
plt.xlabel("Salary")

plt.show()


# 8. Compare Before and After Filtering
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.boxplot(x=df['Salary'])
plt.title("Before Outlier Filtering")

plt.subplot(1, 2, 2)
sns.boxplot(x=df_no_outliers['Salary'])
plt.title("After Outlier Filtering")

plt.tight_layout()
plt.show()


print("\nOUTLIER ANALYSIS COMPLETED!")


# ==========================================
# STEP 6: SALARY DISTRIBUTION ANALYSIS
# ==========================================

print("\n========== SALARY DISTRIBUTION ANALYSIS ==========")

# Use dataset after outlier filtering
analysis_df = df_no_outliers

# Statistical Analysis
print("\n1. Average Salary (Mean):")
print(analysis_df['Salary'].mean())

print("\n2. Median Salary:")
print(analysis_df['Salary'].median())

print("\n3. Minimum Salary:")
print(analysis_df['Salary'].min())

print("\n4. Maximum Salary:")
print(analysis_df['Salary'].max())

print("\n5. Standard Deviation:")
print(analysis_df['Salary'].std())

# Salary Distribution Graph
plt.figure(figsize=(10, 6))

sns.histplot(
    data=analysis_df,
    x='Salary',
    bins=30,
    kde=True
)

plt.title("Salary Distribution Analysis")
plt.xlabel("Salary")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("salary_distribution.png", dpi=300)
plt.show()

print("\nSTEP 6 COMPLETED SUCCESSFULLY!")



# ==========================================
# STEP 7: SALARY ANALYSIS BY JOB TITLE
# ==========================================

print("\n========== SALARY ANALYSIS BY JOB TITLE ==========")

# Average salary by job title
job_salary = analysis_df.groupby('Job Title')['Salary'].mean().sort_values(ascending=False)

print("\n1. Average Salary by Job Title:")
print(job_salary)

# Top 10 highest-paying job titles
top_10_jobs = job_salary.head(10)

print("\n2. Top 10 Highest Paying Job Titles:")
print(top_10_jobs)

# Lowest 10 average salary job titles
bottom_10_jobs = job_salary.tail(10).sort_values()

print("\n3. Lowest 10 Paying Job Titles:")
print(bottom_10_jobs)

# Number of records by job title
job_count = analysis_df['Job Title'].value_counts().head(10)

print("\n4. Top 10 Job Titles by Number of Records:")
print(job_count)

# Visualization: Top 10 highest-paying jobs
plt.figure(figsize=(12, 6))

sns.barplot(
    x=top_10_jobs.values,
    y=top_10_jobs.index
)

plt.title("Top 10 Highest Paying Job Titles")
plt.xlabel("Average Salary")
plt.ylabel("Job Title")
plt.tight_layout()
plt.savefig("top_10_job_salaries.png", dpi=300)
plt.show()

# Visualization: Most common job titles
plt.figure(figsize=(12, 6))

sns.barplot(
    x=job_count.values,
    y=job_count.index
)

plt.title("Top 10 Most Common Job Titles")
plt.xlabel("Number of Records")
plt.ylabel("Job Title")
plt.tight_layout()
plt.savefig("top_10_common_jobs.png", dpi=300)
plt.show()

print("\nSTEP 7 COMPLETED SUCCESSFULLY!")



# ==========================================
# STEP 8: SALARY ANALYSIS BY LOCATION
# ==========================================

print("\n========== SALARY ANALYSIS BY LOCATION ==========")

# Average salary by location
location_salary = (
    analysis_df.groupby('Location')['Salary']
    .mean()
    .sort_values(ascending=False)
)

print("\n1. Average Salary by Location:")
print(location_salary)

# Top 10 highest-paying locations
top_10_locations = location_salary.head(10)

print("\n2. Top 10 Highest Paying Locations:")
print(top_10_locations)

# Lowest 10 average salary locations
bottom_10_locations = location_salary.tail(10).sort_values()

print("\n3. Lowest 10 Paying Locations:")
print(bottom_10_locations)

# Number of salary records by location
location_count = analysis_df['Location'].value_counts().head(10)

print("\n4. Top 10 Locations by Number of Records:")
print(location_count)

# Graph 1: Highest paying locations
plt.figure(figsize=(12, 6))

sns.barplot(
    x=top_10_locations.values,
    y=top_10_locations.index
)

plt.title("Top 10 Highest Paying Locations")
plt.xlabel("Average Salary")
plt.ylabel("Location")
plt.tight_layout()
plt.savefig("top_10_location_salaries.png", dpi=300)
plt.show()

# Graph 2: Most common locations
plt.figure(figsize=(12, 6))

sns.barplot(
    x=location_count.values,
    y=location_count.index
)

plt.title("Top 10 Locations by Salary Records")
plt.xlabel("Number of Records")
plt.ylabel("Location")
plt.tight_layout()
plt.savefig("top_10_location_records.png", dpi=300)
plt.show()

print("\nSTEP 8 COMPLETED SUCCESSFULLY!")


# ==========================================
# STEP 9: SALARY ANALYSIS BY EMPLOYMENT STATUS
# ==========================================

print("\n========== SALARY ANALYSIS BY EMPLOYMENT STATUS ==========")

# Average salary by employment status
employment_salary = (
    analysis_df.groupby('Employment Status')['Salary']
    .mean()
    .sort_values(ascending=False)
)

print("\n1. Average Salary by Employment Status:")
print(employment_salary)

# Minimum salary by employment status
print("\n2. Minimum Salary:")
print(analysis_df.groupby('Employment Status')['Salary'].min())

# Maximum salary by employment status
print("\n3. Maximum Salary:")
print(analysis_df.groupby('Employment Status')['Salary'].max())

# Number of records by employment status
employment_count = analysis_df['Employment Status'].value_counts()

print("\n4. Number of Records:")
print(employment_count)

# Graph 1: Average salary comparison
plt.figure(figsize=(10, 6))

sns.barplot(
    x=employment_salary.index,
    y=employment_salary.values
)

plt.title("Average Salary by Employment Status")
plt.xlabel("Employment Status")
plt.ylabel("Average Salary")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("employment_salary_comparison.png", dpi=300)
plt.show()

# Graph 2: Employment status record count
plt.figure(figsize=(10, 6))

sns.barplot(
    x=employment_count.index,
    y=employment_count.values
)

plt.title("Records by Employment Status")
plt.xlabel("Employment Status")
plt.ylabel("Number of Records")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("employment_records.png", dpi=300)
plt.show()

print("\nSTEP 9 COMPLETED SUCCESSFULLY!")


# ==========================================
# STEP 10: FINAL ANALYSIS & BUSINESS INSIGHTS
# ==========================================

print("\n========== FINAL BUSINESS INSIGHTS ==========")

# Overall salary statistics
overall_mean = analysis_df['Salary'].mean()
overall_median = analysis_df['Salary'].median()
highest_salary = analysis_df['Salary'].max()
lowest_salary = analysis_df['Salary'].min()

print("\n1. Overall Average Salary:", round(overall_mean, 2))
print("2. Overall Median Salary:", round(overall_median, 2))
print("3. Highest Salary:", highest_salary)
print("4. Lowest Salary:", lowest_salary)

# Highest paying job
highest_job = job_salary.idxmax()
highest_job_salary = job_salary.max()

print("\n5. Highest Paying Job:", highest_job)
print("   Average Salary:", round(highest_job_salary, 2))

# Lowest paying job
lowest_job = job_salary.idxmin()
lowest_job_salary = job_salary.min()

print("\n6. Lowest Paying Job:", lowest_job)
print("   Average Salary:", round(lowest_job_salary, 2))

# Highest paying location
highest_location = location_salary.idxmax()
highest_location_salary = location_salary.max()

print("\n7. Highest Paying Location:", highest_location)
print("   Average Salary:", round(highest_location_salary, 2))

# Highest paying employment status
highest_employment = employment_salary.idxmax()
highest_employment_salary = employment_salary.max()

print("\n8. Highest Paying Employment Status:", highest_employment)
print("   Average Salary:", round(highest_employment_salary, 2))

# Total records analysed
print("\n9. Total Records Analysed:", len(analysis_df))

print("\n======================================")
print("SALARY DATA ANALYSIS PROJECT COMPLETED!")
print("======================================")


# ==========================================
# STEP 11: SALARY DATA MINI DASHBOARD
# ==========================================

print("\n========== CREATING MINI DASHBOARD ==========")

# Prepare dashboard data
dashboard_jobs = (
    analysis_df.groupby('Job Title')['Salary']
    .mean().nlargest(10)
)

dashboard_locations = (
    analysis_df.groupby('Location')['Salary']
    .mean().nlargest(10)
)

dashboard_employment = (
    analysis_df.groupby('Employment Status')['Salary']
    .mean().sort_values(ascending=False)
)

# Create dashboard
fig, axes = plt.subplots(2, 2, figsize=(17, 11))

fig.suptitle(
    "SALARY DATA ANALYSIS DASHBOARD",
    fontsize=20,
    fontweight='bold'
)

# KPI Cards at the top
fig.text(0.15, 0.91, f"Total Records\n{len(analysis_df):,}",
         ha='center', fontsize=13, fontweight='bold')

fig.text(0.38, 0.91, f"Average Salary\n{analysis_df['Salary'].mean():,.2f}",
         ha='center', fontsize=13, fontweight='bold')

fig.text(0.62, 0.91, f"Maximum Salary\n{analysis_df['Salary'].max():,.2f}",
         ha='center', fontsize=13, fontweight='bold')

fig.text(0.85, 0.91, f"Minimum Salary\n{analysis_df['Salary'].min():,.2f}",
         ha='center', fontsize=13, fontweight='bold')

# Chart 1: Salary Distribution
sns.histplot(
    data=analysis_df,
    x='Salary',
    bins=30,
    kde=True,
    ax=axes[0, 0]
)
axes[0, 0].set_title("Salary Distribution")
axes[0, 0].set_xlabel("Salary")
axes[0, 0].set_ylabel("Number of Records")

# Chart 2: Top 10 Job Titles
sns.barplot(
    x=dashboard_jobs.values,
    y=dashboard_jobs.index,
    ax=axes[0, 1]
)
axes[0, 1].set_title("Top 10 Highest Paying Job Titles")
axes[0, 1].set_xlabel("Average Salary")
axes[0, 1].set_ylabel("Job Title")

# Chart 3: Top 10 Locations
sns.barplot(
    x=dashboard_locations.values,
    y=dashboard_locations.index,
    ax=axes[1, 0]
)
axes[1, 0].set_title("Top 10 Highest Paying Locations")
axes[1, 0].set_xlabel("Average Salary")
axes[1, 0].set_ylabel("Location")

# Chart 4: Employment Status
sns.barplot(
    x=dashboard_employment.index,
    y=dashboard_employment.values,
    ax=axes[1, 1]
)
axes[1, 1].set_title("Average Salary by Employment Status")
axes[1, 1].set_xlabel("Employment Status")
axes[1, 1].set_ylabel("Average Salary")
axes[1, 1].tick_params(axis='x', rotation=25)

# Dashboard layout
plt.tight_layout(rect=[0, 0, 1, 0.85])

# Save dashboard
plt.savefig(
    "salary_mini_dashboard.png",
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("\nMINI DASHBOARD CREATED SUCCESSFULLY!")
print("Dashboard saved as salary_mini_dashboard.png")
