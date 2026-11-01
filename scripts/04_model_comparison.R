# Compare hierarchical Poisson and negative-binomial models for goals scored and goals conceded.

library(brms)
library(cmdstanr)
library(dplyr)
library(readr)
library(here)
library(posterior)
library(loo)
library(ggplot2)

set.seed(42)

options(brms.backend = "cmdstanr", mc.cores = min(4, parallel::detectCores()))

# load data

data_path <- here("data", "processed_data", "manager_analysis_data.csv")
data <- read_csv(data_path, col_types = cols(Date = col_date(format = "%Y-%m-%d"), ManagerStart = col_date(format = "%Y-%m-%d"), ManagerEnd = col_date(format = "%Y-%m-%d"),.default = col_guess()), show_col_types = FALSE)
message("Loaded ", nrow(data), " rows and ", ncol(data), " columns.")

# prepare modeling variables

data <- data %>% mutate(Team = factor(Team), Opponent = factor(Opponent), Season = factor(Season), HomeFlag = as.integer(HomeFlag),
                        ManagerPeriod = factor(ManagerPeriod, levels = c("Established", "Matches 1-3", "Matches 4-6", "Matches 7-10")))
stopifnot(nrow(data) == 7600, !any(is.na(data$GF)), !any(is.na(data$GA)), !any(is.na(data$ManagerPeriod)))

# load completed Poisson models

goals_poisson_model <- readRDS(here("outputs", "models", "goals_for_poisson_4000.rds"))
goals_against_poisson_model <- readRDS(here("outputs", "models", "goals_against_poisson_4000.rds"))
message("Completed Poisson models loaded.")

# goals-scored model formula

goals_nb_model <- bf(GF ~ HomeFlag + ManagerPeriod + (1 | Team) + (1 | Opponent) + (1 | Season))

goals_nb_priors <- c(prior(normal(log(1.4), 0.20), class = "Intercept"),
                         prior(normal(0, 0.15), class = "b"),
                         prior(normal(0, 0.20), class = "sd", group = "Team"),
                         prior(normal(0, 0.20), class = "sd", group = "Opponent"),
                         prior(normal(0, 0.10), class = "sd", group = "Season"))

# validate specified priors

validated_goals_nb_priors <- validate_prior(prior = goals_nb_priors, formula = goals_nb_model, data = data, family = negbinomial(link = "log"), sample_prior = "only")
print(validated_goals_nb_priors)


# prior-predictive model

goals_nb_prior_model <- brm(formula = goals_nb_model, data = data, family = negbinomial(link = "log"), prior = goals_nb_priors,
                            sample_prior = "only", chains = 2, cores = 2, iter = 1000, warmup = 500,
                            backend = "cmdstanr", seed = 42, refresh = 100,
                            file = here("outputs", "models", "goals_for_negative_binomial_prior"),
                            file_refit = "on_change")


# prior-predictive numerical check

goals_nb_prior_predictions <- posterior_predict(goals_nb_prior_model, ndraws = 200)

goals_nb_prior_summary <- tibble(draw = seq_len(nrow(goals_nb_prior_predictions)),
                                 mean_goals = rowMeans(goals_nb_prior_predictions),
                                 maximum_goals = apply(goals_nb_prior_predictions, 1, max),
                                 proportion_above_9 = rowMeans(goals_nb_prior_predictions > 9))

print(goals_nb_prior_summary %>% summarise(median_mean_goals = median(mean_goals),
                                           lower_mean_goals = quantile(mean_goals, 0.025),
                                           upper_mean_goals = quantile(mean_goals, 0.975),
                                           median_maximum_goals = median(maximum_goals),
                                           upper_maximum_goals = quantile(maximum_goals, 0.975),
                                           median_proportion_above_9 = median(proportion_above_9)))


# prior-predictive plot

goals_nb_prior_plot <- pp_check(goals_nb_prior_model, type = "bars", ndraws = 100)
print(goals_nb_prior_plot)

ggsave(filename = here("outputs", "figures", "goals_negative_binomial_prior_predictive.png"), plot = goals_nb_prior_plot, width = 9, height = 6, dpi = 300)


# posterior smoke-test model

goals_nb_smoke_model <- brm(formula = goals_nb_model, data = data, family = negbinomial(link = "log"), prior = goals_nb_priors,
                            sample_prior = "yes", chains = 2, cores = 2, iter = 1000, warmup = 500,
                            backend = "cmdstanr", seed = 42, control = list(adapt_delta = 0.95), refresh = 100,
                            file = here("outputs", "models", "goals_for_negative_binomial_smoke"),
                            file_refit = "on_change")

print(summary(goals_nb_smoke_model))


# smoke-test diagnostics

goals_nb_smoke_nuts <- nuts_params(goals_nb_smoke_model)
goals_nb_smoke_divergences <- goals_nb_smoke_nuts %>% filter(Parameter == "divergent__") %>% summarise(divergences = sum(Value))
print(goals_nb_smoke_divergences)

goals_nb_smoke_draws <- posterior::as_draws_array(goals_nb_smoke_model)
goals_nb_smoke_diagnostics <- posterior::summarise_draws(goals_nb_smoke_draws, posterior::default_convergence_measures())
valid_goals_nb_smoke_diagnostics <- goals_nb_smoke_diagnostics %>% filter(is.finite(rhat))

print(valid_goals_nb_smoke_diagnostics %>% arrange(desc(rhat)) %>% slice_head(n = 10))
message("Maximum goals-scored negative-binomial smoke R-hat: ", round(max(valid_goals_nb_smoke_diagnostics$rhat), 4))


# full goals-scored negative-binomial model

goals_negative_binomial_model <- brm(formula = goals_nb_model, data = data, family = negbinomial(link = "log"), prior = goals_nb_priors,
                                     sample_prior = "yes", chains = 4, cores = 4, iter = 4000, warmup = 2000,
                                     backend = "cmdstanr", seed = 42, control = list(adapt_delta = 0.95), refresh = 200,
                                     file = here("outputs", "models", "goals_for_negative_binomial_4000"),
                                     file_refit = "on_change")

print(summary(goals_negative_binomial_model))


# full-model diagnostics

goals_nb_nuts <- nuts_params(goals_negative_binomial_model)
goals_nb_divergences <- goals_nb_nuts %>% filter(Parameter == "divergent__") %>% summarise(divergences = sum(Value))
print(goals_nb_divergences)

goals_nb_draws <- posterior::as_draws_array(goals_negative_binomial_model)
goals_nb_diagnostics <- posterior::summarise_draws(goals_nb_draws, posterior::default_convergence_measures())
valid_goals_nb_diagnostics <- goals_nb_diagnostics %>% filter(is.finite(rhat))

print(valid_goals_nb_diagnostics %>% arrange(desc(rhat)) %>% slice_head(n = 10))
message("Maximum goals-scored negative-binomial R-hat: ", round(max(valid_goals_nb_diagnostics$rhat), 4))
message("Minimum goals-scored negative-binomial bulk ESS: ", round(min(valid_goals_nb_diagnostics$ess_bulk), 0))
message("Minimum goals-scored negative-binomial tail ESS: ", round(min(valid_goals_nb_diagnostics$ess_tail), 0))


# save parameter summary

goals_nb_parameter_summary <- posterior::summarise_draws(goals_nb_draws, "mean", "median", "sd",
                                                         ~posterior::quantile2(.x, probs = c(0.025, 0.975)),
                                                         posterior::default_convergence_measures())

write_csv(goals_nb_parameter_summary, here("outputs", "tables", "goals_negative_binomial_summary.csv"))


# posterior-predictive check

goals_nb_posterior_plot <- pp_check(goals_negative_binomial_model, type = "bars", ndraws = 100)
print(goals_nb_posterior_plot)

ggsave(filename = here("outputs", "figures", "goals_negative_binomial_posterior_predictive.png"), plot = goals_nb_posterior_plot, width = 9, height = 6, dpi = 300)

goals_nb_replications <- posterior_predict(goals_negative_binomial_model, ndraws = 500)
goals_nb_replicated_mean <- rowMeans(goals_nb_replications)
goals_nb_replicated_variance <- apply(goals_nb_replications, 1, var)
goals_nb_replicated_zero_proportion <- rowMeans(goals_nb_replications == 0)
goals_nb_replicated_maximum <- apply(goals_nb_replications, 1, max)

goals_nb_predictive_summary <- tibble(metric = c("Mean goals", "Variance of goals", "Zero-goal proportion", "Maximum goals"),
                                      observed = c(mean(data$GF), var(data$GF), mean(data$GF == 0), max(data$GF)),
                                      predicted_median = c(median(goals_nb_replicated_mean), median(goals_nb_replicated_variance), median(goals_nb_replicated_zero_proportion), median(goals_nb_replicated_maximum)),
                                      predicted_lower_95 = c(quantile(goals_nb_replicated_mean, 0.025), quantile(goals_nb_replicated_variance, 0.025), quantile(goals_nb_replicated_zero_proportion, 0.025), quantile(goals_nb_replicated_maximum, 0.025)),
                                      predicted_upper_95 = c(quantile(goals_nb_replicated_mean, 0.975), quantile(goals_nb_replicated_variance, 0.975), quantile(goals_nb_replicated_zero_proportion, 0.975), quantile(goals_nb_replicated_maximum, 0.975)))

print(goals_nb_predictive_summary)
write_csv(goals_nb_predictive_summary, here("outputs", "tables", "goals_negative_binomial_predictive_summary.csv"))


# fixed-effect rate ratios

goals_nb_fixed_effects <- as.data.frame(fixef(goals_negative_binomial_model)) %>%
  tibble::rownames_to_column("term") %>%
  transmute(term,
            log_rate_estimate = Estimate,
            log_rate_lower_95 = Q2.5,
            log_rate_upper_95 = Q97.5,
            rate_ratio = exp(Estimate),
            rate_ratio_lower_95 = exp(Q2.5),
            rate_ratio_upper_95 = exp(Q97.5),
            percent_change = 100 * (exp(Estimate) - 1))

print(goals_nb_fixed_effects)
write_csv(goals_nb_fixed_effects, here("outputs", "tables", "goals_negative_binomial_rate_ratios.csv"))


# shape parameter

goals_nb_posterior_draws <- posterior::as_draws_df(goals_negative_binomial_model)

goals_nb_shape_summary <- tibble(outcome = "Goals scored",
                                 mean_shape = mean(goals_nb_posterior_draws$shape),
                                 median_shape = median(goals_nb_posterior_draws$shape),
                                 shape_lower_95 = quantile(goals_nb_posterior_draws$shape, 0.025),
                                 shape_upper_95 = quantile(goals_nb_posterior_draws$shape, 0.975))

print(goals_nb_shape_summary)


# goals-conceded model formula

goals_against_nb_model <- bf(GA ~ HomeFlag + ManagerPeriod + (1 | Team) + (1 | Opponent) + (1 | Season))


# inspect available prior parameters

goals_against_nb_available_priors <- get_prior(formula = goals_against_nb_model, data = data, family = negbinomial(link = "log"))
print(goals_against_nb_available_priors)


# goals-conceded prior specification

goals_against_nb_priors <- c(prior(normal(log(1.4), 0.20), class = "Intercept"),
                             prior(normal(0, 0.15), class = "b"),
                             prior(normal(0, 0.20), class = "sd", group = "Team"),
                             prior(normal(0, 0.20), class = "sd", group = "Opponent"),
                             prior(normal(0, 0.10), class = "sd", group = "Season"),
                             prior(gamma(2, 0.1), class = "shape"))


# validate goals-conceded priors

validated_goals_against_nb_priors <- validate_prior(prior = goals_against_nb_priors, formula = goals_against_nb_model, data = data, family = negbinomial(link = "log"), sample_prior = "only")
print(validated_goals_against_nb_priors)


# goals-conceded prior-predictive model

goals_against_nb_prior_model <- brm(formula = goals_against_nb_model, data = data, family = negbinomial(link = "log"), prior = goals_against_nb_priors,
                                    sample_prior = "only", chains = 2, cores = 2, iter = 1000, warmup = 500,
                                    backend = "cmdstanr", seed = 42, refresh = 100,
                                    file = here("outputs", "models", "goals_against_negative_binomial_prior"),
                                    file_refit = "on_change")


# goals-conceded prior-predictive numerical check

goals_against_nb_prior_predictions <- posterior_predict(goals_against_nb_prior_model, ndraws = 200)

goals_against_nb_prior_summary <- tibble(draw = seq_len(nrow(goals_against_nb_prior_predictions)),
                                         mean_goals = rowMeans(goals_against_nb_prior_predictions),
                                         maximum_goals = apply(goals_against_nb_prior_predictions, 1, max),
                                         proportion_above_9 = rowMeans(goals_against_nb_prior_predictions > 9))

print(goals_against_nb_prior_summary %>% summarise(median_mean_goals = median(mean_goals),
                                                   lower_mean_goals = quantile(mean_goals, 0.025),
                                                   upper_mean_goals = quantile(mean_goals, 0.975),
                                                   median_maximum_goals = median(maximum_goals),
                                                   upper_maximum_goals = quantile(maximum_goals, 0.975),
                                                   median_proportion_above_9 = median(proportion_above_9)))


# goals-conceded prior-predictive plot

goals_against_nb_prior_plot <- pp_check(goals_against_nb_prior_model, type = "bars", ndraws = 100)
print(goals_against_nb_prior_plot)

ggsave(filename = here("outputs", "figures", "goals_against_negative_binomial_prior_predictive.png"), plot = goals_against_nb_prior_plot, width = 9, height = 6, dpi = 300)


# goals-conceded smoke test

goals_against_nb_smoke_model <- brm(formula = goals_against_nb_model, data = data, family = negbinomial(link = "log"), prior = goals_against_nb_priors,
                                    sample_prior = "yes", chains = 2, cores = 2, iter = 1000, warmup = 500,
                                    backend = "cmdstanr", seed = 42, control = list(adapt_delta = 0.95), refresh = 100,
                                    file = here("outputs", "models", "goals_against_negative_binomial_smoke"),
                                    file_refit = "on_change")

print(summary(goals_against_nb_smoke_model))


# goals-conceded smoke-test diagnostics

goals_against_nb_smoke_nuts <- nuts_params(goals_against_nb_smoke_model)
goals_against_nb_smoke_divergences <- goals_against_nb_smoke_nuts %>% filter(Parameter == "divergent__") %>% summarise(divergences = sum(Value))
print(goals_against_nb_smoke_divergences)

goals_against_nb_smoke_draws <- posterior::as_draws_array(goals_against_nb_smoke_model)
goals_against_nb_smoke_diagnostics <- posterior::summarise_draws(goals_against_nb_smoke_draws, posterior::default_convergence_measures())
valid_goals_against_nb_smoke_diagnostics <- goals_against_nb_smoke_diagnostics %>% filter(is.finite(rhat))

print(valid_goals_against_nb_smoke_diagnostics %>% arrange(desc(rhat)) %>% slice_head(n = 10))
message("Maximum goals-conceded negative-binomial smoke R-hat: ", round(max(valid_goals_against_nb_smoke_diagnostics$rhat), 4))


# full goals-conceded negative-binomial model

goals_against_negative_binomial_model <- brm(formula = goals_against_nb_model, data = data, family = negbinomial(link = "log"), prior = goals_against_nb_priors,
                                             sample_prior = "yes", chains = 4, cores = 4, iter = 4000, warmup = 2000,
                                             backend = "cmdstanr", seed = 42, control = list(adapt_delta = 0.95), refresh = 200,
                                             file = here("outputs", "models", "goals_against_negative_binomial_4000"),
                                             file_refit = "on_change")

print(summary(goals_against_negative_binomial_model))


# goals-conceded convergence diagnostics

goals_against_nb_nuts <- nuts_params(goals_against_negative_binomial_model)
goals_against_nb_divergences <- goals_against_nb_nuts %>% filter(Parameter == "divergent__") %>% summarise(divergences = sum(Value))
print(goals_against_nb_divergences)

goals_against_nb_draws <- posterior::as_draws_array(goals_against_negative_binomial_model)
goals_against_nb_diagnostics <- posterior::summarise_draws(goals_against_nb_draws, posterior::default_convergence_measures())
valid_goals_against_nb_diagnostics <- goals_against_nb_diagnostics %>% filter(is.finite(rhat))

print(valid_goals_against_nb_diagnostics %>% arrange(desc(rhat)) %>% slice_head(n = 10))
message("Maximum goals-conceded negative-binomial R-hat: ", round(max(valid_goals_against_nb_diagnostics$rhat), 4))
message("Minimum goals-conceded negative-binomial bulk ESS: ", round(min(valid_goals_against_nb_diagnostics$ess_bulk), 0))
message("Minimum goals-conceded negative-binomial tail ESS: ", round(min(valid_goals_against_nb_diagnostics$ess_tail), 0))


# save goals-conceded parameter summary

goals_against_nb_parameter_summary <- posterior::summarise_draws(goals_against_nb_draws, "mean", "median", "sd",
                                                                 ~posterior::quantile2(.x, probs = c(0.025, 0.975)),
                                                                 posterior::default_convergence_measures())

write_csv(goals_against_nb_parameter_summary, here("outputs", "tables", "goals_against_negative_binomial_summary.csv"))


# goals-conceded posterior-predictive check

goals_against_nb_posterior_plot <- pp_check(goals_against_negative_binomial_model, type = "bars", ndraws = 100)
print(goals_against_nb_posterior_plot)

ggsave(filename = here("outputs", "figures", "goals_against_negative_binomial_posterior_predictive.png"), plot = goals_against_nb_posterior_plot, width = 9, height = 6, dpi = 300)

goals_against_nb_replications <- posterior_predict(goals_against_negative_binomial_model, ndraws = 500)
against_nb_replicated_mean <- rowMeans(goals_against_nb_replications)
against_nb_replicated_variance <- apply(goals_against_nb_replications, 1, var)
against_nb_replicated_zero_proportion <- rowMeans(goals_against_nb_replications == 0)
against_nb_replicated_maximum <- apply(goals_against_nb_replications, 1, max)

goals_against_nb_predictive_summary <- tibble(metric = c("Mean goals conceded", "Variance of goals conceded", "Clean-sheet proportion", "Maximum goals conceded"),
                                              observed = c(mean(data$GA), var(data$GA), mean(data$GA == 0), max(data$GA)),
                                              predicted_median = c(median(against_nb_replicated_mean), median(against_nb_replicated_variance), median(against_nb_replicated_zero_proportion), median(against_nb_replicated_maximum)),
                                              predicted_lower_95 = c(quantile(against_nb_replicated_mean, 0.025), quantile(against_nb_replicated_variance, 0.025), quantile(against_nb_replicated_zero_proportion, 0.025), quantile(against_nb_replicated_maximum, 0.025)),
                                              predicted_upper_95 = c(quantile(against_nb_replicated_mean, 0.975), quantile(against_nb_replicated_variance, 0.975), quantile(against_nb_replicated_zero_proportion, 0.975), quantile(against_nb_replicated_maximum, 0.975)))

print(goals_against_nb_predictive_summary)
write_csv(goals_against_nb_predictive_summary, here("outputs", "tables", "goals_against_negative_binomial_predictive_summary.csv"))


# goals-conceded rate ratios

goals_against_nb_fixed_effects <- as.data.frame(fixef(goals_against_negative_binomial_model)) %>%
  tibble::rownames_to_column("term") %>%
  transmute(term,
            log_rate_estimate = Estimate,
            log_rate_lower_95 = Q2.5,
            log_rate_upper_95 = Q97.5,
            rate_ratio = exp(Estimate),
            rate_ratio_lower_95 = exp(Q2.5),
            rate_ratio_upper_95 = exp(Q97.5),
            percent_change = 100 * (exp(Estimate) - 1))

print(goals_against_nb_fixed_effects)
write_csv(goals_against_nb_fixed_effects, here("outputs", "tables", "goals_against_negative_binomial_rate_ratios.csv"))


# goals-conceded shape parameter

goals_against_nb_posterior_draws <- posterior::as_draws_df(goals_against_negative_binomial_model)

goals_against_nb_shape_summary <- tibble(outcome = "Goals conceded",
                                         mean_shape = mean(goals_against_nb_posterior_draws$shape),
                                         median_shape = median(goals_against_nb_posterior_draws$shape),
                                         shape_lower_95 = quantile(goals_against_nb_posterior_draws$shape, 0.025),
                                         shape_upper_95 = quantile(goals_against_nb_posterior_draws$shape, 0.975))

print(goals_against_nb_shape_summary)


# combine shape summaries

negative_binomial_shape_summary <- bind_rows(goals_nb_shape_summary, goals_against_nb_shape_summary)

write_csv(negative_binomial_shape_summary, here("outputs", "tables", "negative_binomial_shape_summary.csv"))


# goals-scored PSIS-LOO comparison

message("Calculating goals-scored PSIS-LOO...")

goals_poisson_loo <- loo(goals_poisson_model, cores = 1, pointwise = TRUE)
saveRDS(goals_poisson_loo, here("outputs", "models", "goals_poisson_loo.rds"))
gc()

goals_nb_loo <- loo(goals_negative_binomial_model, cores = 1, pointwise = TRUE)
saveRDS(goals_nb_loo, here("outputs", "models", "goals_negative_binomial_loo.rds"))
gc()

print(goals_poisson_loo)
print(goals_nb_loo)

goals_poisson_pareto_k <- loo::pareto_k_values(goals_poisson_loo)
goals_nb_pareto_k <- loo::pareto_k_values(goals_nb_loo)

message("Goals-scored Poisson observations with Pareto k > 0.7: ", sum(goals_poisson_pareto_k > 0.7))
message("Goals-scored negative-binomial observations with Pareto k > 0.7: ", sum(goals_nb_pareto_k > 0.7))

goals_loo_comparison <- loo_compare(list(Poisson = goals_poisson_loo, Negative_Binomial = goals_nb_loo))
print(goals_loo_comparison)

goals_loo_comparison_table <- as.data.frame(goals_loo_comparison)
write_csv(goals_loo_comparison_table, here("outputs", "tables", "goals_loo_comparison.csv"))

# goals-conceded PSIS-LOO comparison

message("Calculating goals-conceded PSIS-LOO...")

goals_against_poisson_loo <- loo(goals_against_poisson_model, cores = 1, pointwise = TRUE)
saveRDS(goals_against_poisson_loo, here("outputs", "models", "goals_against_poisson_loo.rds"))
gc()

goals_against_nb_loo <- loo(goals_against_negative_binomial_model, cores = 1, pointwise = TRUE)
saveRDS(goals_against_nb_loo, here("outputs", "models", "goals_against_negative_binomial_loo.rds"))
gc()

print(goals_against_poisson_loo)
print(goals_against_nb_loo)

goals_against_poisson_pareto_k <- loo::pareto_k_values(goals_against_poisson_loo)
goals_against_nb_pareto_k <- loo::pareto_k_values(goals_against_nb_loo)

message("Goals-conceded Poisson observations with Pareto k > 0.7: ", sum(goals_against_poisson_pareto_k > 0.7))
message("Goals-conceded negative-binomial observations with Pareto k > 0.7: ", sum(goals_against_nb_pareto_k > 0.7))

goals_against_loo_comparison <- loo_compare(list(Poisson = goals_against_poisson_loo, Negative_Binomial = goals_against_nb_loo))
print(goals_against_loo_comparison)

goals_against_loo_comparison_table <- as.data.frame(goals_against_loo_comparison)
write_csv(goals_against_loo_comparison_table, here("outputs", "tables", "goals_against_loo_comparison.csv"))

# Pareto-k diagnostics

goals_poisson_pareto_k <- loo::pareto_k_values(goals_poisson_loo)
goals_nb_pareto_k <- loo::pareto_k_values(goals_nb_loo)
goals_against_poisson_pareto_k <- loo::pareto_k_values(goals_against_poisson_loo)
goals_against_nb_pareto_k <- loo::pareto_k_values(goals_against_nb_loo)

pareto_k_summary <- tibble(outcome = c("Goals scored", "Goals scored", "Goals conceded", "Goals conceded"),
                           model = c("Poisson", "Negative binomial", "Poisson", "Negative binomial"),
                           maximum_pareto_k = c(max(goals_poisson_pareto_k), max(goals_nb_pareto_k), max(goals_against_poisson_pareto_k), max(goals_against_nb_pareto_k)),
                           count_above_0_5 = c(sum(goals_poisson_pareto_k > 0.5), sum(goals_nb_pareto_k > 0.5), sum(goals_against_poisson_pareto_k > 0.5), sum(goals_against_nb_pareto_k > 0.5)),
                           count_above_0_7 = c(sum(goals_poisson_pareto_k > 0.7), sum(goals_nb_pareto_k > 0.7), sum(goals_against_poisson_pareto_k > 0.7), sum(goals_against_nb_pareto_k > 0.7)),
                           count_above_1 = c(sum(goals_poisson_pareto_k > 1), sum(goals_nb_pareto_k > 1), sum(goals_against_poisson_pareto_k > 1), sum(goals_against_nb_pareto_k > 1)))

print(pareto_k_summary)
write_csv(pareto_k_summary, here("outputs", "tables", "pareto_k_summary.csv"))

# goals-scored posterior probabilities

goals_poisson_draws <- posterior::as_draws_df(goals_poisson_model)
goals_nb_probability_draws <- posterior::as_draws_df(goals_negative_binomial_model)

goals_poisson_probabilities <- tibble(
  outcome = "Goals scored",
  model = "Poisson",
  term = c("Matches 1-3", "Matches 4-6", "Matches 7-10"),
  probability_increase = c(mean(goals_poisson_draws$b_ManagerPeriodMatches1M3 > 0),
                           mean(goals_poisson_draws$b_ManagerPeriodMatches4M6 > 0),
                           mean(goals_poisson_draws$b_ManagerPeriodMatches7M10 > 0)),
  probability_decrease = c(mean(goals_poisson_draws$b_ManagerPeriodMatches1M3 < 0),
                           mean(goals_poisson_draws$b_ManagerPeriodMatches4M6 < 0),
                           mean(goals_poisson_draws$b_ManagerPeriodMatches7M10 < 0)))

goals_nb_probabilities <- tibble(
  outcome = "Goals scored",
  model = "Negative binomial",
  term = c("Matches 1-3", "Matches 4-6", "Matches 7-10"),
  probability_increase = c(mean(goals_nb_probability_draws$b_ManagerPeriodMatches1M3 > 0),
                           mean(goals_nb_probability_draws$b_ManagerPeriodMatches4M6 > 0),
                           mean(goals_nb_probability_draws$b_ManagerPeriodMatches7M10 > 0)),
  probability_decrease = c(mean(goals_nb_probability_draws$b_ManagerPeriodMatches1M3 < 0),
                           mean(goals_nb_probability_draws$b_ManagerPeriodMatches4M6 < 0),
                           mean(goals_nb_probability_draws$b_ManagerPeriodMatches7M10 < 0)))


# goals-conceded posterior probabilities

goals_against_poisson_draws <- posterior::as_draws_df(goals_against_poisson_model)
goals_against_nb_probability_draws <- posterior::as_draws_df(goals_against_negative_binomial_model)

goals_against_poisson_probabilities <- tibble(
  outcome = "Goals conceded",
  model = "Poisson",
  term = c("Matches 1-3", "Matches 4-6", "Matches 7-10"),
  probability_increase = c(mean(goals_against_poisson_draws$b_ManagerPeriodMatches1M3 > 0),
                           mean(goals_against_poisson_draws$b_ManagerPeriodMatches4M6 > 0),
                           mean(goals_against_poisson_draws$b_ManagerPeriodMatches7M10 > 0)),
  probability_decrease = c(mean(goals_against_poisson_draws$b_ManagerPeriodMatches1M3 < 0),
                           mean(goals_against_poisson_draws$b_ManagerPeriodMatches4M6 < 0),
                           mean(goals_against_poisson_draws$b_ManagerPeriodMatches7M10 < 0)))

goals_against_nb_probabilities <- tibble(
  outcome = "Goals conceded",
  model = "Negative binomial",
  term = c("Matches 1-3", "Matches 4-6", "Matches 7-10"),
  probability_increase = c(mean(goals_against_nb_probability_draws$b_ManagerPeriodMatches1M3 > 0),
                           mean(goals_against_nb_probability_draws$b_ManagerPeriodMatches4M6 > 0),
                           mean(goals_against_nb_probability_draws$b_ManagerPeriodMatches7M10 > 0)),
  probability_decrease = c(mean(goals_against_nb_probability_draws$b_ManagerPeriodMatches1M3 < 0),
                           mean(goals_against_nb_probability_draws$b_ManagerPeriodMatches4M6 < 0),
                           mean(goals_against_nb_probability_draws$b_ManagerPeriodMatches7M10 < 0)))


# combine posterior probabilities

manager_period_posterior_probabilities <- bind_rows(goals_poisson_probabilities,
                                                    goals_nb_probabilities,
                                                    goals_against_poisson_probabilities,
                                                    goals_against_nb_probabilities) %>%
  mutate(probability_beneficial = if_else(outcome == "Goals scored", probability_increase, probability_decrease))

print(manager_period_posterior_probabilities)
write_csv(manager_period_posterior_probabilities, here("outputs", "tables", "manager_period_posterior_probabilities.csv"))


# compare poisson and negative-binomial rate ratios

# Poisson rate ratios

goals_poisson_effects <- as.data.frame(fixef(goals_poisson_model)) %>%
  tibble::rownames_to_column("term") %>%
  transmute(outcome = "Goals scored",
            model = "Poisson",
            term,
            rate_ratio = exp(Estimate),
            rate_ratio_lower_95 = exp(Q2.5),
            rate_ratio_upper_95 = exp(Q97.5),
            percent_change = 100 * (exp(Estimate) - 1))

goals_against_poisson_effects <- as.data.frame(fixef(goals_against_poisson_model)) %>%
  tibble::rownames_to_column("term") %>%
  transmute(outcome = "Goals conceded",
            model = "Poisson",
            term,
            rate_ratio = exp(Estimate),
            rate_ratio_lower_95 = exp(Q2.5),
            rate_ratio_upper_95 = exp(Q97.5),
            percent_change = 100 * (exp(Estimate) - 1))


# negative-binomial rate ratios

goals_nb_effects <- goals_nb_fixed_effects %>%
  mutate(outcome = "Goals scored", model = "Negative binomial") %>%
  select(outcome, model, term, rate_ratio, rate_ratio_lower_95, rate_ratio_upper_95, percent_change)

goals_against_nb_effects <- goals_against_nb_fixed_effects %>%
  mutate(outcome = "Goals conceded", model = "Negative binomial") %>%
  select(outcome, model, term, rate_ratio, rate_ratio_lower_95, rate_ratio_upper_95, percent_change)


# combine model rate ratios

all_model_rate_ratios <- bind_rows(goals_poisson_effects, goals_nb_effects, goals_against_poisson_effects, goals_against_nb_effects)
print(all_model_rate_ratios)
write_csv(all_model_rate_ratios, here("outputs", "tables", "poisson_negative_binomial_rate_ratios.csv"))


# manager-period model comparison

manager_period_model_comparison <- all_model_rate_ratios %>% filter(grepl("^ManagerPeriod", term))
print(manager_period_model_comparison)
write_csv(manager_period_model_comparison, here("outputs", "tables", "manager_period_model_comparison.csv"))
