# Deployment Guide for Render

This guide explains how to deploy the Football Analyst application to Render using the `render.yaml` configuration file.

## Prerequisites

- A GitHub account with this repository pushed to it.
- A [Render](https://render.com/) account.

## Steps

1.  **Push to GitHub**: Ensure all your latest changes, including `render.yaml`, are pushed to your GitHub repository.

2.  **Connect to Render**:

    - Log in to your Render dashboard.
    - Click on **New +** and select **Blueprint**.
    - Connect your GitHub account if you haven't already.
    - Select the repository containing this project.

3.  **Deploy**:

    - Render will automatically detect the `render.yaml` file.
    - It will propose creating two services:
      - `football-analyst-api` (Web Service)
      - `football-analyst-web` (Static Site)
    - Click **Apply** or **Create Resources**.

4.  **Verification**:
    - Wait for the deployment to finish.
    - The frontend service (`football-analyst-web`) will provide a URL (e.g., `https://football-analyst-web.onrender.com`).
    - Visit this URL to use your application.
    - The frontend is automatically configured to talk to the backend via the `VITE_API_URL` environment variable defined in the blueprint.

## Troubleshooting

- **Build Failures**: Check the logs in the Render dashboard.
- **API Connection Issues**: Ensure the `VITE_API_URL` environment variable is correctly set in the frontend service settings (it should be set automatically by the blueprint).
