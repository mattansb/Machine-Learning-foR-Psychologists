metric_by_event <- function(
  data,
  metric_set,
  truth,
  estimate,
  ...,
  .all = FALSE
) {
  stopifnot(inherits(
    metric_set,
    c("class_prob_metric_set", "prob_metric", "class_metric")
  ))
  cl <- match.call(expand.dots = FALSE)
  cl[[1]] <- as.name(as.character(cl$metric_set))
  cl[["..."]] <- NULL
  cl[["metric_set"]] <- NULL
  cl[["event_level"]] <- "first"
  truth_name <- as.character(cl$truth)
  levels <- levels(data[[truth_name]])
  estimate_name <- as.character(cl$estimate)
  prob_names <- as.character(substitute(list(...)))[-1]
  has_est <- length(estimate_name) > 0L
  has_prob <- all(nzchar(prob_names))
  fct_binarize <- function(.f, lvl) {
    forcats::fct_collapse(.f, Yes = lvl, other_level = "No")
  }
  out <- dplyr::mutate(
    dplyr::bind_rows(
      purrr::set_names(
        purrr::imap(levels, function(lvl, i) {
          tmp_data <- data
          tmp_cl <- cl
          tmp_data[[truth_name]] <- fct_binarize(tmp_data[[truth_name]], lvl)
          if (has_est) {
            tmp_data[[estimate_name]] <- fct_binarize(
              tmp_data[[estimate_name]],
              lvl
            )
          }
          if (has_prob) {
            tmp_cl[[length(tmp_cl) + 1]] <- as.name(prob_names[i])
          }
          tmp_cl$data <- tmp_data
          eval.parent(tmp_cl)
        }),
        nm = levels
      ),
      .id = ".class"
    ),
    .estimator = "event"
  )
  if (isFALSE(.all)) {
    if (has_prob) {
      cl[length(cl) + seq_along(prob_names)] <- lapply(prob_names, as.name)
    }
    out_raw <- dplyr::filter_out(
      eval.parent(cl),
      .data$.estimator %in%
        c("macro", "macro_weighted", "micro", "hand_till")
    )
    out <- dplyr::bind_rows(
      dplyr::anti_join(out, out_raw, by = ".metric"),
      out_raw
    )
  }
  if (inherits(data, "grouped_df")) {
    out <- dplyr::arrange(
      dplyr::relocate(out, dplyr::all_of(dplyr::group_vars(data)), .before = 1),
      dplyr::pick(dplyr::all_of(dplyr::group_vars(data)))
    )
  }
  out
}
