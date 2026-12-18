// Copyright (C) 2008 Danil Kirsanov, MIT License
// Hardened and adapted for C++17 intrusive heap, sparse reset, and const Mesh in TVB.

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "geodesic_algorithm_exact_elements.hpp"
#include "geodesic_constants.hpp"
#include "geodesic_memory.hpp"
#include "geodesic_mesh.hpp"

namespace tvb::geodesic_internal {

class GeodesicAlgorithmExact {
 public:
  explicit GeodesicAlgorithmExact(const Mesh* mesh)
      : m_max_propagation_distance(GEODESIC_INF),
        m_mesh(mesh),
        m_propagation_distance_stopped(GEODESIC_INF),
        m_memory_allocator(
            mesh != nullptr
                ? std::clamp<size_t>(mesh->edges().size() / 8u, 1024u, 16384u)
                : 1024u),
        m_edge_interval_lists(mesh != nullptr ? mesh->edges().size() : 0u) {
    if (mesh == nullptr) {
      throw std::invalid_argument("GeodesicAlgorithmExact requires non-null Mesh");
    }
    const size_t n_edges = mesh->edges().size();
    for (size_t i = 0; i < n_edges; ++i) {
      m_edge_interval_lists[i].initialize(&mesh->edges()[i]);
    }
    const size_t initial_reserve = std::min<size_t>(n_edges, 4096u);
    m_touched_edges.reserve(initial_reserve);
    m_queue.reserve(initial_reserve);
  }

  ~GeodesicAlgorithmExact() = default;

  GeodesicAlgorithmExact(const GeodesicAlgorithmExact&) = delete;
  GeodesicAlgorithmExact& operator=(const GeodesicAlgorithmExact&) = delete;

  void propagate(const std::vector<SurfacePoint>& sources,
                 double max_propagation_distance = GEODESIC_INF,
                 const std::vector<SurfacePoint>* stop_points = nullptr);

  unsigned best_source(const SurfacePoint& point,
                       double& best_source_distance) const noexcept;

  const std::vector<uint32_t>& touched_edges() const noexcept {
    return m_touched_edges;
  }

  double propagation_distance_stopped() const noexcept {
    return m_propagation_distance_stopped;
  }

  const IntervalList* edge_interval_list(uint32_t edge_id) const noexcept {
    return &m_edge_interval_lists[edge_id];
  }

  const Mesh* mesh() const noexcept { return m_mesh; }

 private:
  void set_stop_conditions(const std::vector<SurfacePoint>* stop_points,
                           double stop_distance);
  double stop_distance() const noexcept { return m_max_propagation_distance; }

  void update_list_and_queue(list_pointer list,
                             IntervalWithStop* candidates,
                             unsigned num_candidates);

  unsigned compute_propagated_parameters(double pseudo_x,
                                         double pseudo_y,
                                         double d,
                                         double start,
                                         double end,
                                         double alpha,
                                         double L,
                                         bool first_interval,
                                         bool last_interval,
                                         bool turn_left,
                                         bool turn_right,
                                         IntervalWithStop* candidates) const noexcept;

  void construct_propagated_intervals(bool invert,
                                      const_edge_pointer edge,
                                      const_face_pointer face,
                                      IntervalWithStop* candidates,
                                      unsigned& num_candidates,
                                      const Interval* source_interval) const noexcept;

  static double compute_positive_intersection(double start,
                                            double pseudo_x,
                                            double pseudo_y,
                                            double sin_alpha,
                                            double cos_alpha) noexcept;

  unsigned intersect_intervals(interval_pointer zero,
                               const IntervalWithStop* one) noexcept;

  interval_pointer best_first_interval(const SurfacePoint& point,
                                       double& best_total_distance,
                                       double& best_interval_position,
                                       unsigned& best_source_index) const noexcept;

  bool check_stop_conditions(unsigned& index) const noexcept;

  void clear() noexcept {
    m_queue.clear();
    for (uint32_t eid : m_touched_edges) {
      m_edge_interval_lists[eid].clear();
    }
    m_touched_edges.clear();
    m_memory_allocator.clear();
    m_propagation_distance_stopped = GEODESIC_INF;
  }

  list_pointer interval_list(const_edge_pointer e) noexcept {
    return &m_edge_interval_lists[e->id()];
  }
  const IntervalList* interval_list(const_edge_pointer e) const noexcept {
    return &m_edge_interval_lists[e->id()];
  }

  void set_sources(const std::vector<SurfacePoint>& sources) {
    m_sources.initialize(sources);
  }

  void initialize_propagation_data();

  static void list_edges_visible_from_source(
      const_base_pointer p,
      std::vector<const_edge_pointer>& storage);

  bool erase_from_queue(interval_pointer p) noexcept;

  typedef std::pair<const_vertex_pointer, double> stop_vertex_with_distance_type;
  std::vector<stop_vertex_with_distance_type> m_stop_vertices;
  double m_max_propagation_distance;
  const Mesh* m_mesh;
  double m_propagation_distance_stopped;

  IntervalMinHeap m_queue;
  MemoryAllocator<Interval> m_memory_allocator;
  std::vector<IntervalList> m_edge_interval_lists;
  std::vector<uint32_t> m_touched_edges;

  enum MapType { OLD, NEW };
  MapType map[5]{};
  double start[6]{};
  interval_pointer i_new[5]{};

  SortedSources m_sources;
};

inline void GeodesicAlgorithmExact::set_stop_conditions(
    const std::vector<SurfacePoint>* stop_points,
    double stop_distance_val) {
  m_max_propagation_distance = stop_distance_val;
  if (stop_points == nullptr) {
    m_stop_vertices.clear();
    return;
  }

  m_stop_vertices.resize(stop_points->size());
  std::vector<const_vertex_pointer> possible_vertices;
  possible_vertices.reserve(4u);

  for (size_t i = 0; i < stop_points->size(); ++i) {
    const SurfacePoint* point = &(*stop_points)[i];
    possible_vertices.clear();
    m_mesh->closest_vertices(point, &possible_vertices);

    const_vertex_pointer closest_vertex = nullptr;
    double min_distance = GEODESIC_INF;
    for (size_t j = 0; j < possible_vertices.size(); ++j) {
      const double distance = point->distance(possible_vertices[j]);
      if (distance < min_distance) {
        min_distance = distance;
        closest_vertex = possible_vertices[j];
      }
    }
    if (closest_vertex == nullptr) {
      throw std::logic_error("Geodesic stop point has no closest mesh vertex");
    }
    m_stop_vertices[i].first = closest_vertex;
    m_stop_vertices[i].second = min_distance;
  }
}

inline double GeodesicAlgorithmExact::compute_positive_intersection(
    double start_val,
    double pseudo_x,
    double pseudo_y,
    double sin_alpha,
    double cos_alpha) noexcept {
  assert(pseudo_y < 0.0);

  const double denominator = sin_alpha * (pseudo_x - start_val) - cos_alpha * pseudo_y;
  if (denominator < 0.0) {
    return -1.0;
  }

  const double numerator = -pseudo_y * start_val;
  if (numerator < 1e-30) {
    return 0.0;
  }
  if (denominator < 1e-30) {
    return -1.0;
  }
  return numerator / denominator;
}

inline void GeodesicAlgorithmExact::list_edges_visible_from_source(
    const_base_pointer p,
    std::vector<const_edge_pointer>& storage) {
  assert(p != nullptr && p->type() != UNDEFINED_POINT);

  if (p->type() == FACE) {
    const_face_pointer f = static_cast<const_face_pointer>(p);
    for (unsigned i = 0; i < 3; ++i) {
      storage.push_back(f->adjacent_edges()[i]);
    }
  } else if (p->type() == EDGE) {
    storage.push_back(static_cast<const_edge_pointer>(p));
  } else {
    const_vertex_pointer v = static_cast<const_vertex_pointer>(p);
    for (unsigned i = 0; i < v->adjacent_edges().size(); ++i) {
      storage.push_back(v->adjacent_edges()[i]);
    }
  }
}

inline bool GeodesicAlgorithmExact::erase_from_queue(interval_pointer p) noexcept {
  if (p->heap_index() != Interval::kInvalidHeapIndex) {
    m_queue.erase(p);
    return true;
  }
  return false;
}

inline unsigned GeodesicAlgorithmExact::intersect_intervals(
    interval_pointer zero,
    const IntervalWithStop* one) noexcept {
  assert(zero->edge()->id() == one->edge()->id());
  assert(zero->stop() > one->start() && zero->start() < one->stop());
  assert(one->min() < GEODESIC_INF / 10.0);

  const double local_epsilon = SMALLEST_INTERVAL_RATIO * one->edge()->length();

  unsigned N = 0;
  if (zero->min() > GEODESIC_INF / 10.0) {
    start[0] = zero->start();
    if (zero->start() < one->start() - local_epsilon) {
      map[0] = OLD;
      start[1] = one->start();
      map[1] = NEW;
      N = 2;
    } else {
      map[0] = NEW;
      N = 1;
    }

    if (zero->stop() > one->stop() + local_epsilon) {
      map[N] = OLD;
      start[N++] = one->stop();
    }

    start[N + 1] = zero->stop();
    return N;
  }

  const double local_small_epsilon = 1e-8 * one->edge()->length();

  const double D = zero->d() - one->d();
  const double x0 = zero->pseudo_x();
  const double x1 = one->pseudo_x();
  const double R0 = x0 * x0 + zero->pseudo_y() * zero->pseudo_y();
  const double R1 = x1 * x1 + one->pseudo_y() * one->pseudo_y();

  double inter[2];
  int Ninter = 0;

  if (std::abs(D) < local_epsilon) {
    const double denom = x1 - x0;
    if (std::abs(denom) > local_small_epsilon) {
      inter[0] = (R1 - R0) / (2.0 * denom);
      Ninter = 1;
    }
  } else {
    const double D2 = D * D;
    const double Q = 0.5 * (R1 - R0 - D2);
    const double X = x0 - x1;

    const double A = X * X - D2;
    const double B = Q * X + D2 * x0;
    const double C = Q * Q - D2 * R0;

    if (std::abs(A) < local_small_epsilon) {
      if (std::abs(B) > local_small_epsilon) {
        inter[0] = -C / B;
        Ninter = 1;
      }
    } else {
      double det = B * B - A * C;
      if (det > local_small_epsilon * local_small_epsilon) {
        det = std::sqrt(det);
        if (A > 0.0) {
          inter[0] = (-B - det) / A;
          inter[1] = (-B + det) / A;
        } else {
          inter[0] = (-B + det) / A;
          inter[1] = (-B - det) / A;
        }

        if (inter[1] - inter[0] > local_small_epsilon) {
          Ninter = 2;
        } else {
          Ninter = 1;
        }
      } else if (det >= 0.0) {
        inter[0] = -B / A;
        Ninter = 1;
      }
    }
  }

  const double left = std::max(zero->start(), one->start());
  const double right = std::min(zero->stop(), one->stop());

  double good_start[4];
  good_start[0] = left;
  int Ngood_start = 1;

  for (int i = 0; i < Ninter; ++i) {
    const double x = inter[i];
    if (x > left + local_epsilon && x < right - local_epsilon) {
      good_start[Ngood_start++] = x;
    }
  }
  good_start[Ngood_start++] = right;

  MapType mid_map[3];
  for (int i = 0; i < Ngood_start - 1; ++i) {
    const double mid = (good_start[i] + good_start[i + 1]) * 0.5;
    mid_map[i] = zero->signal(mid) <= one->signal(mid) ? OLD : NEW;
  }

  N = 0;
  if (zero->start() < left - local_epsilon) {
    if (mid_map[0] == OLD) {
      good_start[0] = zero->start();
    } else {
      map[N] = OLD;
      start[N++] = zero->start();
    }
  }

  for (int i = 0; i < Ngood_start - 1; ++i) {
    const MapType current_map = mid_map[i];
    if (N == 0 || map[N - 1] != current_map) {
      map[N] = current_map;
      start[N++] = good_start[i];
    }
  }

  if (zero->stop() > one->stop() + local_epsilon) {
    if (N == 0 || map[N - 1] == NEW) {
      map[N] = OLD;
      start[N++] = one->stop();
    }
  }

  start[0] = zero->start();
  assert(N <= 5u);
  return N;
}

inline void GeodesicAlgorithmExact::initialize_propagation_data() {
  clear();

  IntervalWithStop candidate;
  std::vector<const_edge_pointer> edges_visible_from_source;
  edges_visible_from_source.reserve(16u);

  for (unsigned i = 0; i < static_cast<unsigned>(m_sources.size()); ++i) {
    const SurfacePoint* source = &m_sources[i];

    edges_visible_from_source.clear();
    list_edges_visible_from_source(source->base_element(),
                                   edges_visible_from_source);

    for (size_t j = 0; j < edges_visible_from_source.size(); ++j) {
      const_edge_pointer e = edges_visible_from_source[j];
      candidate.initialize(e, source, i);
      candidate.stop() = e->length();
      candidate.compute_min_distance(candidate.stop());
      candidate.direction() = Interval::FROM_SOURCE;

      update_list_and_queue(interval_list(e), &candidate, 1);
    }
  }
}

inline void GeodesicAlgorithmExact::propagate(
    const std::vector<SurfacePoint>& sources,
    double max_propagation_distance,
    const std::vector<SurfacePoint>* stop_points) {
  set_stop_conditions(stop_points, max_propagation_distance);
  set_sources(sources);
  initialize_propagation_data();

  unsigned satisfied_index = 0;
  unsigned iterations = 0;
  IntervalWithStop candidates[2];

  while (!m_queue.empty()) {
    unsigned const check_period = 10u;
    if (iterations++ % check_period == 0u) {
      if (check_stop_conditions(satisfied_index)) {
        break;
      }
    }

    interval_pointer min_interval = m_queue.pop_top();
    const_edge_pointer edge = min_interval->edge();

    assert(min_interval->d() < GEODESIC_INF);

    const bool first_interval = (min_interval->start() == 0.0);
    const bool last_interval = (min_interval->next() == nullptr);

    const bool turn_left = edge->v0()->saddle_or_boundary();
    const bool turn_right = edge->v1()->saddle_or_boundary();

    for (unsigned i = 0; i < edge->adjacent_faces().size(); ++i) {
      if (!edge->is_boundary()) {
        if ((i == 0 && min_interval->direction() == Interval::FROM_FACE_0) ||
            (i == 1 && min_interval->direction() == Interval::FROM_FACE_1)) {
          continue;
        }
      }

      const_face_pointer face = edge->adjacent_faces()[i];
      const_edge_pointer next_edge = face->next_edge(edge, edge->v0());

      unsigned num_propagated = compute_propagated_parameters(
          min_interval->pseudo_x(),
          min_interval->pseudo_y(),
          min_interval->d(),
          min_interval->start(),
          min_interval->stop(),
          face->vertex_angle(edge->v0()),
          next_edge->length(),
          first_interval,
          last_interval,
          turn_left,
          turn_right,
          candidates);

      bool propagate_to_right = true;

      if (num_propagated > 0u) {
        if (candidates[num_propagated - 1u].stop() != next_edge->length()) {
          propagate_to_right = false;
        }

        const bool invert = (next_edge->v0()->id() != edge->v0()->id());
        construct_propagated_intervals(invert,
                                       next_edge,
                                       face,
                                       candidates,
                                       num_propagated,
                                       min_interval);
        if (num_propagated > 0u) {
          update_list_and_queue(interval_list(next_edge),
                                candidates,
                                num_propagated);
        }
      }

      if (propagate_to_right) {
        const double length = edge->length();
        next_edge = face->next_edge(edge, edge->v1());

        num_propagated = compute_propagated_parameters(
            length - min_interval->pseudo_x(),
            min_interval->pseudo_y(),
            min_interval->d(),
            length - min_interval->stop(),
            length - min_interval->start(),
            face->vertex_angle(edge->v1()),
            next_edge->length(),
            last_interval,
            first_interval,
            turn_right,
            turn_left,
            candidates);

        if (num_propagated > 0u) {
          const bool invert = (next_edge->v0()->id() != edge->v1()->id());
          construct_propagated_intervals(invert,
                                         next_edge,
                                         face,
                                         candidates,
                                         num_propagated,
                                         min_interval);
          if (num_propagated > 0u) {
            update_list_and_queue(interval_list(next_edge),
                                  candidates,
                                  num_propagated);
          }
        }
      }
    }
  }

  m_propagation_distance_stopped =
      m_queue.empty() ? GEODESIC_INF : m_queue.top()->min();
}

inline bool GeodesicAlgorithmExact::check_stop_conditions(unsigned& index) const noexcept {
  const double queue_distance =
      m_queue.empty() ? GEODESIC_INF : m_queue.top()->min();
  if (queue_distance >= stop_distance()) {
    return true;
  }

  if (m_stop_vertices.empty()) {
    return false;
  }

  while (index < m_stop_vertices.size()) {
    const_vertex_pointer v = m_stop_vertices[index].first;
    const unsigned n_adj = v->adjacent_edges().size();
    if (n_adj == 0u) {
      // Isolated vertices never receive propagated intervals (0 if source, +inf otherwise).
      ++index;
      continue;
    }

    double distance = GEODESIC_INF;
    for (unsigned i = 0; i < n_adj; ++i) {
      const_edge_pointer edge = v->adjacent_edges()[i];
      const double d = edge->v0()->id() == v->id()
                           ? interval_list(edge)->signal(0.0)
                           : interval_list(edge)->signal(edge->length());
      if (d < distance) {
        distance = d;
      }
    }

    if (queue_distance < distance + m_stop_vertices[index].second) {
      return false;
    }
    ++index;
  }
  return true;
}

inline void GeodesicAlgorithmExact::update_list_and_queue(
    list_pointer list,
    IntervalWithStop* candidates,
    unsigned num_candidates) {
  if (num_candidates == 0u) {
    return;
  }
  assert(num_candidates <= 2u);
  const_edge_pointer edge = list->edge();
  const double local_epsilon = SMALLEST_INTERVAL_RATIO * edge->length();

  if (list->first() == nullptr) {
    m_touched_edges.push_back(edge->id());

    interval_pointer* p = &list->first();
    IntervalWithStop* first = nullptr;
    IntervalWithStop* second = nullptr;

    if (num_candidates == 1u) {
      first = candidates;
      second = candidates;
      first->compute_min_distance(first->stop());
    } else {
      if (candidates->start() <= (candidates + 1)->start()) {
        first = candidates;
        second = candidates + 1;
      } else {
        first = candidates + 1;
        second = candidates;
      }
      assert(first->stop() == second->start());

      first->compute_min_distance(first->stop());
      second->compute_min_distance(second->stop());
    }

    if (first->start() > 0.0) {
      *p = m_memory_allocator.allocate();
      (*p)->initialize(edge);
      p = &(*p)->next();
    }

    *p = m_memory_allocator.allocate();
    (*p)->heap_index() = Interval::kInvalidHeapIndex;
    (*p)->copy_payload_from(*first);
    m_queue.insert(*p);

    if (num_candidates == 2u) {
      p = &(*p)->next();
      *p = m_memory_allocator.allocate();
      (*p)->heap_index() = Interval::kInvalidHeapIndex;
      (*p)->copy_payload_from(*second);
      m_queue.insert(*p);
    }

    if (second->stop() < edge->length()) {
      p = &(*p)->next();
      *p = m_memory_allocator.allocate();
      (*p)->initialize(edge);
      (*p)->start() = second->stop();
    } else {
      (*p)->next() = nullptr;
    }
    return;
  }

  bool propagate_flag = false;

  for (unsigned i = 0; i < num_candidates; ++i) {
    const IntervalWithStop* q = &candidates[i];
    interval_pointer previous = nullptr;

    interval_pointer p = list->first();
    assert(p->start() == 0.0);

    while (p != nullptr && p->stop() - local_epsilon < q->start()) {
      p = p->next();
    }

    while (p != nullptr && p->start() < q->stop() - local_epsilon) {
      const unsigned N = intersect_intervals(p, q);

      if (N == 1u) {
        if (map[0] == OLD) {
          if (previous != nullptr) {
            previous->next() = p;
            previous->compute_min_distance(p->start());
            m_queue.insert(previous);
            previous = nullptr;
          }
          p = p->next();
        } else if (previous != nullptr) {
          previous->next() = p->next();
          erase_from_queue(p);
          m_memory_allocator.deallocate(p);
          p = previous->next();
        } else {
          previous = p;
          interval_pointer next = p->next();
          erase_from_queue(p);
          previous->copy_payload_from(*q);
          previous->start() = start[0];
          previous->next() = next;
          p = next;
        }
        continue;
      }

      // Erase p from the heap BEFORE taking the value snapshot in swap.
      propagate_flag = erase_from_queue(p);
      Interval swap;
      swap.copy_payload_from(*p);

      for (unsigned j = 1u; j < N; ++j) {
        i_new[j] = m_memory_allocator.allocate();
        i_new[j]->heap_index() = Interval::kInvalidHeapIndex;
      }

      if (map[0] == OLD) {
        if (previous != nullptr) {
          previous->next() = p;
          previous->compute_min_distance(previous->stop());
          m_queue.insert(previous);
          previous = nullptr;
        }
        i_new[0] = p;
        p->next() = i_new[1];
        p->start() = start[0];
      } else if (previous != nullptr) {
        i_new[0] = previous;
        previous->next() = i_new[1];
        m_memory_allocator.deallocate(p);
        previous = nullptr;
      } else {
        i_new[0] = p;
        p->copy_payload_from(*q);
        p->next() = i_new[1];
        p->start() = start[0];
      }

      assert(previous == nullptr);

      for (unsigned j = 1u; j < N; ++j) {
        interval_pointer current_interval = i_new[j];
        if (map[j] == OLD) {
          current_interval->copy_payload_from(swap);
        } else {
          current_interval->copy_payload_from(*q);
        }

        if (j == N - 1u) {
          current_interval->next() = swap.next();
        } else {
          current_interval->next() = i_new[j + 1u];
        }
        current_interval->start() = start[j];
      }

      for (unsigned j = 0; j < N; ++j) {
        if (j == N - 1u && map[j] == NEW) {
          previous = i_new[j];
        } else {
          interval_pointer current_interval = i_new[j];
          current_interval->compute_min_distance(current_interval->stop());
          if (map[j] == NEW || (map[j] == OLD && propagate_flag)) {
            m_queue.insert(current_interval);
          }
        }
      }

      p = swap.next();
    }

    if (previous != nullptr) {
      previous->compute_min_distance(previous->stop());
      m_queue.insert(previous);
      previous = nullptr;
    }
  }
}

inline unsigned GeodesicAlgorithmExact::compute_propagated_parameters(
    double pseudo_x,
    double pseudo_y,
    double d,
    double begin,
    double end,
    double alpha,
    double L,
    bool first_interval,
    bool last_interval,
    bool turn_left,
    bool turn_right,
    IntervalWithStop* candidates) const noexcept {
  assert(pseudo_y <= 0.0);
  assert(d < GEODESIC_INF / 10.0);
  assert(begin <= end);
  assert(first_interval ? (begin == 0.0) : true);

  IntervalWithStop* p = candidates;

  if (std::abs(pseudo_y) <= 1e-30) {
    if (first_interval && pseudo_x <= 0.0) {
      p->start() = 0.0;
      p->stop() = L;
      p->d() = d - pseudo_x;
      p->pseudo_x() = 0.0;
      p->pseudo_y() = 0.0;
      return 1u;
    }
    if (last_interval && pseudo_x >= end) {
      p->start() = 0.0;
      p->stop() = L;
      p->d() = d + pseudo_x - end;
      p->pseudo_x() = end * std::cos(alpha);
      p->pseudo_y() = -end * std::sin(alpha);
      return 1u;
    }
    if (pseudo_x >= begin && pseudo_x <= end) {
      p->start() = 0.0;
      p->stop() = L;
      p->d() = d;
      p->pseudo_x() = pseudo_x * std::cos(alpha);
      p->pseudo_y() = -pseudo_x * std::sin(alpha);
      return 1u;
    }
    return 0u;
  }

  const double sin_alpha = std::sin(alpha);
  const double cos_alpha = std::cos(alpha);

  const double L1 = compute_positive_intersection(
      begin, pseudo_x, pseudo_y, sin_alpha, cos_alpha);

  if (L1 < 0.0 || L1 >= L) {
    if (first_interval && turn_left) {
      p->start() = 0.0;
      p->stop() = L;
      p->d() = d + std::sqrt(pseudo_x * pseudo_x + pseudo_y * pseudo_y);
      p->pseudo_y() = 0.0;
      p->pseudo_x() = 0.0;
      return 1u;
    }
    return 0u;
  }

  const double L2 = compute_positive_intersection(
      end, pseudo_x, pseudo_y, sin_alpha, cos_alpha);

  if (L2 < 0.0 || L2 >= L) {
    p->start() = L1;
    p->stop() = L;
    p->d() = d;
    p->pseudo_x() = cos_alpha * pseudo_x + sin_alpha * pseudo_y;
    p->pseudo_y() = -sin_alpha * pseudo_x + cos_alpha * pseudo_y;
    return 1u;
  }

  p->start() = L1;
  p->stop() = L2;
  p->d() = d;
  p->pseudo_x() = cos_alpha * pseudo_x + sin_alpha * pseudo_y;
  p->pseudo_y() = -sin_alpha * pseudo_x + cos_alpha * pseudo_y;
  assert(p->pseudo_y() <= 0.0);

  if (!(last_interval && turn_right)) {
    return 1u;
  }

  p = candidates + 1;
  p->start() = L2;
  p->stop() = L;
  const double dx = pseudo_x - end;
  p->d() = d + std::sqrt(dx * dx + pseudo_y * pseudo_y);
  p->pseudo_x() = end * cos_alpha;
  p->pseudo_y() = -end * sin_alpha;
  return 2u;
}

inline void GeodesicAlgorithmExact::construct_propagated_intervals(
    bool invert,
    const_edge_pointer edge,
    const_face_pointer face,
    IntervalWithStop* candidates,
    unsigned& num_candidates,
    const Interval* source_interval) const noexcept {
  const double edge_length = edge->length();
  const double local_epsilon = SMALLEST_INTERVAL_RATIO * edge_length;

  if (num_candidates == 2u) {
    const double s_min = std::min(candidates[0].start(), candidates[1].start());
    const double s_max = std::max(candidates[0].stop(), candidates[1].stop());
    if (candidates[0].stop() - candidates[0].start() < local_epsilon) {
      candidates[0] = candidates[1];
      num_candidates = 1u;
      candidates[0].start() = s_min;
      candidates[0].stop() = s_max;
    } else if (candidates[1].stop() - candidates[1].start() < local_epsilon) {
      num_candidates = 1u;
      candidates[0].start() = s_min;
      candidates[0].stop() = s_max;
    }
  }

  if (num_candidates == 1u &&
      candidates[0].stop() - candidates[0].start() < local_epsilon) {
    num_candidates = 0u;
    return;
  }

  IntervalWithStop* first = nullptr;
  IntervalWithStop* second = nullptr;
  if (num_candidates == 1u) {
    first = candidates;
    second = candidates;
  } else {
    if (candidates[0].start() <= candidates[1].start()) {
      first = &candidates[0];
      second = &candidates[1];
    } else {
      first = &candidates[1];
      second = &candidates[0];
    }
    assert(first->stop() == second->start());
  }

  if (first->start() < local_epsilon) {
    first->start() = 0.0;
  }
  if (edge_length - second->stop() < local_epsilon) {
    second->stop() = edge_length;
  }

  const Interval::DirectionType direction =
      edge->adjacent_faces()[0]->id() == face->id() ? Interval::FROM_FACE_0
                                                    : Interval::FROM_FACE_1;

  if (!invert) {
    for (unsigned i = 0; i < num_candidates; ++i) {
      IntervalWithStop* p = candidates + i;
      p->next() = (i == num_candidates - 1u) ? nullptr : candidates + i + 1u;
      p->edge() = edge;
      p->direction() = direction;
      p->source_index() = source_interval->source_index();
      p->min() = 0.0;
      p->heap_index() = Interval::kInvalidHeapIndex;
      assert(p->start() < p->stop());
    }
  } else {
    for (unsigned i = 0; i < num_candidates; ++i) {
      IntervalWithStop* p = candidates + i;
      p->next() = (i == 0u) ? nullptr : candidates + i - 1u;
      p->edge() = edge;
      p->direction() = direction;
      p->source_index() = source_interval->source_index();

      p->pseudo_x() = edge_length - p->pseudo_x();
      const double new_start = edge_length - p->stop();
      p->stop() = edge_length - p->start();
      p->start() = new_start;
      p->min() = 0.0;
      p->heap_index() = Interval::kInvalidHeapIndex;

      assert(p->start() < p->stop());
      assert(p->start() >= 0.0);
      assert(p->stop() <= edge->length());
    }
  }
}

inline unsigned GeodesicAlgorithmExact::best_source(
    const SurfacePoint& point,
    double& best_source_distance) const noexcept {
  double best_interval_position = 0.0;
  unsigned best_source_index = 0;

  best_first_interval(point,
                      best_source_distance,
                      best_interval_position,
                      best_source_index);
  return best_source_index;
}

inline interval_pointer GeodesicAlgorithmExact::best_first_interval(
    const SurfacePoint& point,
    double& best_total_distance,
    double& best_interval_position,
    unsigned& best_source_index) const noexcept {
  assert(point.type() != UNDEFINED_POINT);

  interval_pointer best_interval = nullptr;
  best_total_distance = GEODESIC_INF;
  best_interval_position = 0.0;
  best_source_index = 0;

  if (point.type() == EDGE) {
    const_edge_pointer e = static_cast<const_edge_pointer>(point.base_element());
    const IntervalList* list = interval_list(e);
    best_interval_position = std::min(point.distance(e->v0()), e->length());
    best_interval = list->covering_interval(best_interval_position);
    if (best_interval != nullptr) {
      best_total_distance = best_interval->signal(best_interval_position);
      best_source_index = best_interval->source_index();
    }
  } else if (point.type() == FACE) {
    const_face_pointer f = static_cast<const_face_pointer>(point.base_element());
    for (unsigned i = 0; i < 3; ++i) {
      const_edge_pointer e = f->adjacent_edges()[i];
      const IntervalList* list = interval_list(e);

      double offset = 0.0;
      double distance = GEODESIC_INF;
      interval_pointer interval = nullptr;
      list->find_closest_point(&point, offset, distance, interval);

      if (interval != nullptr && distance < best_total_distance) {
        best_interval = interval;
        best_total_distance = distance;
        best_interval_position = offset;
        best_source_index = interval->source_index();
      }
    }

    auto local_sources = m_sources.sources(f);
    for (auto it = local_sources.first; it != local_sources.second; ++it) {
      const SurfacePointWithIndex* source = *it;
      const double distance = point.distance(source);
      if (distance < best_total_distance) {
        best_interval = nullptr;
        best_total_distance = distance;
        best_interval_position = 0.0;
        best_source_index = source->index();
      }
    }
  } else if (point.type() == VERTEX) {
    const_vertex_pointer v = static_cast<const_vertex_pointer>(point.base_element());
    if (v->adjacent_edges().size() == 0u) {
      auto local_sources = m_sources.sources(v);
      if (local_sources.first != local_sources.second) {
        best_total_distance = 0.0;
        best_interval_position = 0.0;
        best_source_index = (*local_sources.first)->index();
      }
    } else {
      for (unsigned i = 0; i < v->adjacent_edges().size(); ++i) {
        const_edge_pointer e = v->adjacent_edges()[i];
        const IntervalList* list = interval_list(e);
        const double position = (e->v0()->id() == v->id()) ? 0.0 : e->length();
        interval_pointer interval = list->covering_interval(position);
        if (interval != nullptr) {
          const double distance = interval->signal(position);
          if (distance < best_total_distance) {
            best_interval = interval;
            best_total_distance = distance;
            best_interval_position = position;
            best_source_index = interval->source_index();
          }
        }
      }
    }
  }

  if (best_total_distance > m_propagation_distance_stopped) {
    best_total_distance = GEODESIC_INF;
    return nullptr;
  }
  return best_interval;
}

}  // namespace tvb::geodesic_internal
