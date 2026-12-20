import axios from 'axios';
import type { 
  PricingRequest, 
  PricingResponse, 
  ShapSummary, 
  BacktestSummary, 
  ValidationSummary, 
  ProjectMetrics 
} from '../types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const getProjectMetrics = async (): Promise<ProjectMetrics> => {
  const response = await apiClient.get<ProjectMetrics>('/project-metrics');
  return response.data;
};

export const predictPrice = async (request: PricingRequest): Promise<PricingResponse> => {
  const response = await apiClient.post<PricingResponse>('/predict-price', request);
  return response.data;
};

export const getShapSummary = async (): Promise<ShapSummary[]> => {
  const response = await apiClient.get<ShapSummary[]>('/shap-summary');
  return response.data;
};

export const getBacktestSummary = async (): Promise<BacktestSummary> => {
  const response = await apiClient.get<BacktestSummary>('/backtest-summary');
  return response.data;
};

export const getValidationSummary = async (): Promise<ValidationSummary> => {
  const response = await apiClient.get<ValidationSummary>('/validation-summary');
  return response.data;
};
