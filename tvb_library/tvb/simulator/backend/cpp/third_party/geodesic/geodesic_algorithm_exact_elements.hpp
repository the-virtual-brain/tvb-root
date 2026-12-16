// Copyright (C) 2008 Danil Kirsanov, MIT License
// Hardened and adapted for C++17 intrusive heap & const Mesh in TVB.

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "geodesic_constants.hpp"
#include "geodesic_memory.hpp"
#include "geodesic_mesh_elements.hpp"

namespace tvb::geodesic_internal {

class Interval;
class IntervalList;
typedef Interval* interval_pointer;
typedef IntervalList* list_pointer;

class Interval {
 public:
  static constexpr uint32_t kInvalidHeapIndex = 0xFFFFFFFFu;

  Interval() noexcept
      : m_start(0.0),
        m_d(GEODESIC_INF),
        m_pseudo_x(0.0),
        m_pseudo_y(0.0),
        m_min(GEODESIC_INF),
        m_next(nullptr),
        m_edge(nullptr),
        m_source_index(0),
        m_direction(UNDEFINED_DIRECTION),
        m_heap_index(kInvalidHeapIndex) {}

  ~Interval() = default;

  enum DirectionType {
    FROM_FACE_0,
    FROM_FACE_1,
    FROM_SOURCE,
    UNDEFINED_DIRECTION
  };

  void copy_payload_from(const Interval& rhs) noexcept {
    m_start = rhs.m_start;
    m_d = rhs.m_d;
    m_pseudo_x = rhs.m_pseudo_x;
    m_pseudo_y = rhs.m_pseudo_y;
    m_min = rhs.m_min;
    m_next = rhs.m_next;
    m_edge = rhs.m_edge;
    m_source_index = rhs.m_source_index;
    m_direction = rhs.m_direction;
  }

  double signal(double x) const noexcept {
    assert(x >= 0.0 && x <= m_edge->length());

    if (m_d == GEODESIC_INF) {
      return GEODESIC_INF;
    }
    const double dx = x - m_pseudo_x;
    if (m_pseudo_y == 0.0) {
      return m_d + std::abs(dx);
    }
    return m_d + std::sqrt(dx * dx + m_pseudo_y * m_pseudo_y);
  }

  double max_distance(double end) const noexcept {
    if (m_d == GEODESIC_INF) {
      return GEODESIC_INF;
    }
    const double a = std::abs(m_start - m_pseudo_x);
    const double b = std::abs(end - m_pseudo_x);
    return a > b ? m_d + std::sqrt(a * a + m_pseudo_y * m_pseudo_y)
                 : m_d + std::sqrt(b * b + m_pseudo_y * m_pseudo_y);
  }

  void compute_min_distance(double stop_val) noexcept {
    assert(stop_val > m_start);

    if (m_d == GEODESIC_INF) {
      m_min = GEODESIC_INF;
    } else if (m_start > m_pseudo_x) {
      m_min = signal(m_start);
    } else if (stop_val < m_pseudo_x) {
      m_min = signal(stop_val);
    } else {
      assert(m_pseudo_y <= 0.0);
      m_min = m_d - m_pseudo_y;
    }
  }

  bool operator()(const Interval* x, const Interval* y) const noexcept {
    if (x->min() != y->min()) {
      return x->min() < y->min();
    }
    if (x->start() != y->start()) {
      return x->start() < y->start();
    }
    return x->edge()->id() < y->edge()->id();
  }

  double stop() const noexcept {
    return m_next ? m_next->start() : m_edge->length();
  }

  static double hypotenuse(double a, double b) noexcept {
    return std::sqrt(a * a + b * b);
  }

  void find_closest_point(double const x,
                          double const y,
                          double& offset,
                          double& distance) const noexcept;

  double& start() noexcept { return m_start; }
  double start() const noexcept { return m_start; }
  double& d() noexcept { return m_d; }
  double d() const noexcept { return m_d; }
  double& pseudo_x() noexcept { return m_pseudo_x; }
  double pseudo_x() const noexcept { return m_pseudo_x; }
  double& pseudo_y() noexcept { return m_pseudo_y; }
  double pseudo_y() const noexcept { return m_pseudo_y; }
  double& min() noexcept { return m_min; }
  double min() const noexcept { return m_min; }
  interval_pointer& next() noexcept { return m_next; }
  interval_pointer next() const noexcept { return m_next; }
  const_edge_pointer& edge() noexcept { return m_edge; }
  const_edge_pointer edge() const noexcept { return m_edge; }
  DirectionType& direction() noexcept { return m_direction; }
  DirectionType direction() const noexcept { return m_direction; }
  bool visible_from_source() const noexcept { return m_direction == FROM_SOURCE; }
  unsigned& source_index() noexcept { return m_source_index; }
  unsigned source_index() const noexcept { return m_source_index; }
  uint32_t& heap_index() noexcept { return m_heap_index; }
  uint32_t heap_index() const noexcept { return m_heap_index; }

  void initialize(const_edge_pointer edge,
                  const SurfacePoint* point = nullptr,
                  unsigned source_index = 0) noexcept;

 protected:
  double m_start;
  double m_d;
  double m_pseudo_x;
  double m_pseudo_y;
  double m_min;

  interval_pointer m_next;
  const_edge_pointer m_edge;
  unsigned m_source_index;
  DirectionType m_direction;
  uint32_t m_heap_index;
};

struct IntervalWithStop : public Interval {
 public:
  IntervalWithStop() noexcept : m_stop(0.0) {}
  double& stop() noexcept { return m_stop; }
  double stop() const noexcept { return m_stop; }

 protected:
  double m_stop;
};

class IntervalList {
 public:
  IntervalList() noexcept : m_first(nullptr), m_edge(nullptr) {}
  ~IntervalList() = default;

  void clear() noexcept { m_first = nullptr; }

  void initialize(const_edge_pointer e) noexcept {
    m_edge = e;
    m_first = nullptr;
  }

  interval_pointer covering_interval(double offset) const noexcept {
    assert(offset >= 0.0 && offset <= m_edge->length());

    interval_pointer p = m_first;
    while (p != nullptr && p->stop() < offset) {
      p = p->next();
    }
    return p;
  }

  void find_closest_point(const SurfacePoint* point,
                          double& offset,
                          double& distance,
                          interval_pointer& interval) const noexcept {
    interval_pointer p = m_first;
    distance = GEODESIC_INF;
    interval = nullptr;
    offset = 0.0;

    double x = 0.0, y = 0.0;
    m_edge->local_coordinates(point, x, y);

    while (p != nullptr) {
      if (p->min() < GEODESIC_INF) {
        double o = 0.0, d = GEODESIC_INF;
        p->find_closest_point(x, y, o, d);
        if (d < distance) {
          distance = d;
          offset = o;
          interval = p;
        }
      }
      p = p->next();
    }
  }

  double signal(double x) const noexcept {
    interval_pointer interval = covering_interval(x);
    return interval != nullptr ? interval->signal(x) : GEODESIC_INF;
  }

  interval_pointer& first() noexcept { return m_first; }
  interval_pointer first() const noexcept { return m_first; }
  const_edge_pointer& edge() noexcept { return m_edge; }
  const_edge_pointer edge() const noexcept { return m_edge; }

 private:
  interval_pointer m_first;
  const_edge_pointer m_edge;
};

class IntervalMinHeap {
 public:
  bool empty() const noexcept { return m_data.empty(); }
  size_t size() const noexcept { return m_data.size(); }

  interval_pointer top() const noexcept {
    assert(!m_data.empty());
    return m_data.front();
  }

  void reserve(size_t cap) { m_data.reserve(cap); }

  void insert(interval_pointer p) {
    assert(p != nullptr);
    assert(p->heap_index() == Interval::kInvalidHeapIndex);
    if (m_data.size() >= static_cast<size_t>(Interval::kInvalidHeapIndex)) {
      throw std::overflow_error("Geodesic interval heap capacity exceeded");
    }
    const uint32_t idx = static_cast<uint32_t>(m_data.size());
    p->heap_index() = idx;
    m_data.push_back(p);
    sift_up(idx);
  }

  interval_pointer pop_top() noexcept {
    assert(!m_data.empty());
    interval_pointer top_ptr = m_data.front();
    top_ptr->heap_index() = Interval::kInvalidHeapIndex;
    if (m_data.size() == 1u) {
      m_data.pop_back();
      return top_ptr;
    }
    interval_pointer last = m_data.back();
    m_data.pop_back();
    m_data.front() = last;
    last->heap_index() = 0u;
    sift_down(0u);
    return top_ptr;
  }

  void erase(interval_pointer p) noexcept {
    assert(p != nullptr);
    const uint32_t idx = p->heap_index();
    assert(idx != Interval::kInvalidHeapIndex);
    assert(idx < m_data.size() && m_data[idx] == p);
    p->heap_index() = Interval::kInvalidHeapIndex;
    const uint32_t last_idx = static_cast<uint32_t>(m_data.size() - 1u);
    if (idx == last_idx) {
      m_data.pop_back();
      return;
    }
    interval_pointer moved = m_data[last_idx];
    m_data.pop_back();
    m_data[idx] = moved;
    moved->heap_index() = idx;
    if (idx > 0u && less(moved, m_data[(idx - 1u) >> 1u])) {
      sift_up(idx);
    } else {
      sift_down(idx);
    }
  }

  void clear() noexcept {
    for (interval_pointer p : m_data) {
      p->heap_index() = Interval::kInvalidHeapIndex;
    }
    m_data.clear();
  }

 private:
  static bool less(const Interval* x, const Interval* y) noexcept {
    if (x->min() != y->min()) {
      return x->min() < y->min();
    }
    if (x->start() != y->start()) {
      return x->start() < y->start();
    }
    return x->edge()->id() < y->edge()->id();
  }

  void sift_up(uint32_t idx) noexcept {
    interval_pointer item = m_data[idx];
    while (idx > 0u) {
      const uint32_t parent = (idx - 1u) >> 1u;
      interval_pointer p_item = m_data[parent];
      if (!less(item, p_item)) {
        break;
      }
      m_data[idx] = p_item;
      p_item->heap_index() = idx;
      idx = parent;
    }
    m_data[idx] = item;
    item->heap_index() = idx;
  }

  void sift_down(uint32_t idx) noexcept {
    const uint32_t n = static_cast<uint32_t>(m_data.size());
    interval_pointer item = m_data[idx];
    for (;;) {
      const uint32_t left = (idx << 1u) + 1u;
      if (left >= n) {
        break;
      }
      uint32_t best = left;
      const uint32_t right = left + 1u;
      if (right < n && less(m_data[right], m_data[left])) {
        best = right;
      }
      if (!less(m_data[best], item)) {
        break;
      }
      m_data[idx] = m_data[best];
      m_data[idx]->heap_index() = idx;
      idx = best;
    }
    m_data[idx] = item;
    item->heap_index() = idx;
  }

  std::vector<interval_pointer> m_data;
};

class SurfacePointWithIndex : public SurfacePoint {
 public:
  unsigned index() const noexcept { return m_index; }

  void initialize(const SurfacePoint& p, unsigned index_val) noexcept {
    SurfacePoint::initialize(p);
    m_index = index_val;
  }

  bool operator()(const SurfacePointWithIndex* x,
                  const SurfacePointWithIndex* y) const noexcept {
    assert(x->type() != UNDEFINED_POINT && y->type() != UNDEFINED_POINT);
    if (x->type() != y->type()) {
      return x->type() < y->type();
    }
    return x->base_element()->id() < y->base_element()->id();
  }

 private:
  unsigned m_index = 0;
};

class SortedSources : public std::vector<SurfacePointWithIndex> {
 private:
  typedef std::vector<SurfacePointWithIndex*> sorted_vector_type;

 public:
  typedef sorted_vector_type::const_iterator sorted_iterator;
  typedef std::pair<sorted_iterator, sorted_iterator> sorted_iterator_pair;

  sorted_iterator_pair sources(const_base_pointer mesh_element) const noexcept {
    SurfacePointWithIndex dummy;
    dummy.base_element() = mesh_element;
    return std::equal_range(m_sorted.begin(),
                            m_sorted.end(),
                            &dummy,
                            m_compare_less);
  }

  bool has_element(const_base_pointer mesh_element) const noexcept {
    auto pair = sources(mesh_element);
    return pair.first != pair.second;
  }

  void initialize(const std::vector<SurfacePoint>& srcs) {
    resize(srcs.size());
    m_sorted.resize(srcs.size());
    for (size_t i = 0; i < srcs.size(); ++i) {
      SurfacePointWithIndex& p = (*this)[static_cast<unsigned>(i)];
      p.initialize(srcs[i], static_cast<unsigned>(i));
      m_sorted[i] = &p;
    }
    std::sort(m_sorted.begin(), m_sorted.end(), m_compare_less);
  }

  SurfacePointWithIndex& operator[](unsigned i) noexcept {
    assert(i < size());
    return *(begin() + i);
  }

  const SurfacePointWithIndex& operator[](unsigned i) const noexcept {
    assert(i < size());
    return *(begin() + i);
  }

 private:
  sorted_vector_type m_sorted;
  SurfacePointWithIndex m_compare_less;
};

inline void Interval::find_closest_point(double const rs,
                                         double const hs,
                                         double& r,
                                         double& d_out) const noexcept {
  if (m_d == GEODESIC_INF) {
    r = GEODESIC_INF;
    d_out = GEODESIC_INF;
    return;
  }

  const double hc = -m_pseudo_y;
  const double rc = m_pseudo_x;
  const double end = stop();

  const double local_epsilon = SMALLEST_INTERVAL_RATIO * m_edge->length();
  if (std::abs(hs + hc) < local_epsilon) {
    if (rs <= m_start) {
      r = m_start;
      d_out = signal(m_start) + std::abs(rs - m_start);
    } else if (rs >= end) {
      r = end;
      d_out = signal(end) + std::abs(end - rs);
    } else {
      r = rs;
      d_out = signal(rs);
    }
  } else {
    const double ri = (rs * hc + hs * rc) / (hs + hc);
    if (ri < m_start) {
      r = m_start;
      d_out = signal(m_start) + hypotenuse(m_start - rs, hs);
    } else if (ri > end) {
      r = end;
      d_out = signal(end) + hypotenuse(end - rs, hs);
    } else {
      r = ri;
      d_out = m_d + hypotenuse(rc - rs, hc + hs);
    }
  }
}

inline void Interval::initialize(const_edge_pointer edge_ptr,
                                 const SurfacePoint* source,
                                 unsigned source_idx) noexcept {
  m_next = nullptr;
  m_direction = UNDEFINED_DIRECTION;
  m_edge = edge_ptr;
  m_source_index = source_idx;
  m_heap_index = kInvalidHeapIndex;

  m_start = 0.0;
  if (source == nullptr) {
    m_d = GEODESIC_INF;
    m_min = GEODESIC_INF;
    return;
  }
  m_d = 0.0;

  if (source->base_element()->type() == VERTEX) {
    if (source->base_element()->id() == edge_ptr->v0()->id()) {
      m_pseudo_x = 0.0;
      m_pseudo_y = 0.0;
      m_min = 0.0;
      return;
    }
    if (source->base_element()->id() == edge_ptr->v1()->id()) {
      m_pseudo_x = stop();
      m_pseudo_y = 0.0;
      m_min = 0.0;
      return;
    }
  }

  edge_ptr->local_coordinates(source, m_pseudo_x, m_pseudo_y);
  m_pseudo_y = -m_pseudo_y;
  compute_min_distance(stop());
}

}  // namespace tvb::geodesic_internal
