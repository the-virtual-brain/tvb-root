// Copyright (C) 2008 Danil Kirsanov, MIT License
// Hardened and adapted for C++17 const-safe Mesh sharing in TVB.

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>

namespace tvb::geodesic_internal {

class Vertex;
class Edge;
class Face;
class Mesh;
class MeshElementBase;

typedef const Vertex* const_vertex_pointer;
typedef const Edge* const_edge_pointer;
typedef const Face* const_face_pointer;
typedef const Mesh* const_mesh_pointer;
typedef const MeshElementBase* const_base_pointer;

typedef Vertex* vertex_pointer;
typedef Edge* edge_pointer;
typedef Face* face_pointer;
typedef Mesh* mesh_pointer;
typedef MeshElementBase* base_pointer;

template <class Data>
class SimpleVector {
 public:
  SimpleVector() noexcept : m_size(0), m_begin(nullptr) {}

  typedef Data* iterator;
  typedef const Data* const_iterator;

  unsigned size() const noexcept { return m_size; }
  iterator begin() noexcept { return m_begin; }
  iterator end() noexcept { return m_begin + m_size; }
  const_iterator begin() const noexcept { return m_begin; }
  const_iterator end() const noexcept { return m_begin + m_size; }

  template <class DataPointer>
  void set_allocation(DataPointer begin_ptr, unsigned size) noexcept {
    assert(begin_ptr != nullptr || size == 0);
    m_size = size;
    m_begin = static_cast<iterator>(begin_ptr);
  }

  Data& operator[](unsigned i) noexcept {
    assert(i < m_size);
    return *(m_begin + i);
  }

  const Data& operator[](unsigned i) const noexcept {
    assert(i < m_size);
    return *(m_begin + i);
  }

  void clear() noexcept {
    m_size = 0;
    m_begin = nullptr;
  }

 private:
  unsigned m_size;
  Data* m_begin;
};

enum PointType {
  VERTEX,
  EDGE,
  FACE,
  UNDEFINED_POINT
};

class MeshElementBase {
 public:
  typedef SimpleVector<vertex_pointer> vertex_pointer_vector;
  typedef SimpleVector<edge_pointer> edge_pointer_vector;
  typedef SimpleVector<face_pointer> face_pointer_vector;

  MeshElementBase() noexcept : m_id(0), m_type(UNDEFINED_POINT) {}

  vertex_pointer_vector& adjacent_vertices() noexcept { return m_adjacent_vertices; }
  const vertex_pointer_vector& adjacent_vertices() const noexcept { return m_adjacent_vertices; }

  edge_pointer_vector& adjacent_edges() noexcept { return m_adjacent_edges; }
  const edge_pointer_vector& adjacent_edges() const noexcept { return m_adjacent_edges; }

  face_pointer_vector& adjacent_faces() noexcept { return m_adjacent_faces; }
  const face_pointer_vector& adjacent_faces() const noexcept { return m_adjacent_faces; }

  unsigned& id() noexcept { return m_id; }
  unsigned id() const noexcept { return m_id; }
  PointType type() const noexcept { return m_type; }

 protected:
  vertex_pointer_vector m_adjacent_vertices;
  edge_pointer_vector m_adjacent_edges;
  face_pointer_vector m_adjacent_faces;

  unsigned m_id;
  PointType m_type;
};

class Point3D {
 public:
  Point3D() noexcept : m_coordinates{0.0, 0.0, 0.0} {}
  explicit Point3D(const Point3D* p) noexcept {
    m_coordinates[0] = p->x();
    m_coordinates[1] = p->y();
    m_coordinates[2] = p->z();
  }

  double* xyz() noexcept { return m_coordinates; }
  const double* xyz() const noexcept { return m_coordinates; }
  double& x() noexcept { return m_coordinates[0]; }
  double& y() noexcept { return m_coordinates[1]; }
  double& z() noexcept { return m_coordinates[2]; }
  double x() const noexcept { return m_coordinates[0]; }
  double y() const noexcept { return m_coordinates[1]; }
  double z() const noexcept { return m_coordinates[2]; }

  void set(double new_x, double new_y, double new_z) noexcept {
    m_coordinates[0] = new_x;
    m_coordinates[1] = new_y;
    m_coordinates[2] = new_z;
  }

  void set(const double* data) noexcept {
    m_coordinates[0] = data[0];
    m_coordinates[1] = data[1];
    m_coordinates[2] = data[2];
  }

  double distance(const double* v) const noexcept {
    double dx = m_coordinates[0] - v[0];
    double dy = m_coordinates[1] - v[1];
    double dz = m_coordinates[2] - v[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }

  double distance(const Point3D* v) const noexcept {
    return distance(v->xyz());
  }

  void add(const Point3D* v) noexcept {
    m_coordinates[0] += v->x();
    m_coordinates[1] += v->y();
    m_coordinates[2] += v->z();
  }

  void multiply(double v) noexcept {
    m_coordinates[0] *= v;
    m_coordinates[1] *= v;
    m_coordinates[2] *= v;
  }

 private:
  double m_coordinates[3];
};

class Vertex : public MeshElementBase, public Point3D {
 public:
  Vertex() noexcept : m_saddle_or_boundary(false) { m_type = VERTEX; }
  ~Vertex() = default;

  bool& saddle_or_boundary() noexcept { return m_saddle_or_boundary; }
  bool saddle_or_boundary() const noexcept { return m_saddle_or_boundary; }

 private:
  bool m_saddle_or_boundary;
};

class Face : public MeshElementBase {
 public:
  Face() noexcept : m_corner_angles{0.0, 0.0, 0.0} { m_type = FACE; }
  ~Face() = default;

  const_edge_pointer opposite_edge(const_vertex_pointer v) const noexcept;
  const_vertex_pointer opposite_vertex(const_edge_pointer e) const noexcept;
  const_edge_pointer next_edge(const_edge_pointer e, const_vertex_pointer v) const noexcept;

  double vertex_angle(const_vertex_pointer v) const noexcept {
    for (unsigned i = 0; i < 3; ++i) {
      if (adjacent_vertices()[i]->id() == v->id()) {
        return m_corner_angles[i];
      }
    }
    assert(0);
    return 0.0;
  }

  double* corner_angles() noexcept { return m_corner_angles; }
  const double* corner_angles() const noexcept { return m_corner_angles; }

 private:
  double m_corner_angles[3];
};

class Edge : public MeshElementBase {
 public:
  Edge() noexcept : m_length(0.0) { m_type = EDGE; }
  ~Edge() = default;

  double& length() noexcept { return m_length; }
  double length() const noexcept { return m_length; }

  const_face_pointer opposite_face(const_face_pointer f) const noexcept {
    if (adjacent_faces().size() == 1) {
      assert(adjacent_faces()[0]->id() == f->id());
      return nullptr;
    }
    assert(adjacent_faces()[0]->id() == f->id() ||
           adjacent_faces()[1]->id() == f->id());
    return adjacent_faces()[0]->id() == f->id() ? adjacent_faces()[1]
                                                : adjacent_faces()[0];
  }

  const_vertex_pointer opposite_vertex(const_vertex_pointer v) const noexcept {
    assert(belongs(v));
    return adjacent_vertices()[0]->id() == v->id() ? adjacent_vertices()[1]
                                                   : adjacent_vertices()[0];
  }

  bool belongs(const_vertex_pointer v) const noexcept {
    return adjacent_vertices()[0]->id() == v->id() ||
           adjacent_vertices()[1]->id() == v->id();
  }

  bool is_boundary() const noexcept { return adjacent_faces().size() == 1; }

  const_vertex_pointer v0() const noexcept { return adjacent_vertices()[0]; }
  const_vertex_pointer v1() const noexcept { return adjacent_vertices()[1]; }

  void local_coordinates(const Point3D* point,
                         double& x,
                         double& y) const noexcept {
    double d0 = point->distance(v0());
    if (d0 < 1e-50) {
      x = 0.0;
      y = 0.0;
      return;
    }

    double d1 = point->distance(v1());
    if (d1 < 1e-50) {
      x = m_length;
      y = 0.0;
      return;
    }

    x = m_length / 2.0 + (d0 * d0 - d1 * d1) / (2.0 * m_length);
    y = std::sqrt(std::max(0.0, d0 * d0 - x * x));
  }

 private:
  double m_length;
};

class SurfacePoint : public Point3D {
 public:
  SurfacePoint() noexcept : m_p(nullptr) {}

  explicit SurfacePoint(const_vertex_pointer v) noexcept
      : Point3D(v), m_p(v) {}

  explicit SurfacePoint(const_face_pointer f) noexcept : m_p(f) {
    set(0.0, 0.0, 0.0);
    add(f->adjacent_vertices()[0]);
    add(f->adjacent_vertices()[1]);
    add(f->adjacent_vertices()[2]);
    multiply(1.0 / 3.0);
  }

  SurfacePoint(const_edge_pointer e, double a = 0.5) noexcept : m_p(e) {
    double b = 1.0 - a;
    const_vertex_pointer v0_ptr = e->adjacent_vertices()[0];
    const_vertex_pointer v1_ptr = e->adjacent_vertices()[1];
    x() = b * v0_ptr->x() + a * v1_ptr->x();
    y() = b * v0_ptr->y() + a * v1_ptr->y();
    z() = b * v0_ptr->z() + a * v1_ptr->z();
  }

  SurfacePoint(const_base_pointer g,
               double x_val,
               double y_val,
               double z_val) noexcept
      : m_p(g) {
    set(x_val, y_val, z_val);
  }

  void initialize(SurfacePoint const& p) noexcept { *this = p; }

  ~SurfacePoint() = default;

  PointType type() const noexcept {
    return m_p ? m_p->type() : UNDEFINED_POINT;
  }
  const_base_pointer& base_element() noexcept { return m_p; }
  const_base_pointer base_element() const noexcept { return m_p; }

 protected:
  const_base_pointer m_p;
};

inline const_edge_pointer Face::opposite_edge(const_vertex_pointer v) const noexcept {
  for (unsigned i = 0; i < 3; ++i) {
    const_edge_pointer e = adjacent_edges()[i];
    if (!e->belongs(v)) {
      return e;
    }
  }
  assert(0);
  return nullptr;
}

inline const_vertex_pointer Face::opposite_vertex(const_edge_pointer e) const noexcept {
  for (unsigned i = 0; i < 3; ++i) {
    const_vertex_pointer v = adjacent_vertices()[i];
    if (!e->belongs(v)) {
      return v;
    }
  }
  assert(0);
  return nullptr;
}

inline const_edge_pointer Face::next_edge(const_edge_pointer e,
                                          const_vertex_pointer v) const noexcept {
  assert(e->belongs(v));
  for (unsigned i = 0; i < 3; ++i) {
    const_edge_pointer next = adjacent_edges()[i];
    if (e->id() != next->id() && next->belongs(v)) {
      return next;
    }
  }
  assert(0);
  return nullptr;
}

struct HalfEdge {
  unsigned face_id;
  unsigned vertex_0;
  unsigned vertex_1;
};

inline bool operator<(const HalfEdge& x, const HalfEdge& y) noexcept {
  if (x.vertex_0 == y.vertex_0) {
    return x.vertex_1 < y.vertex_1;
  }
  return x.vertex_0 < y.vertex_0;
}

inline bool operator!=(const HalfEdge& x, const HalfEdge& y) noexcept {
  return x.vertex_0 != y.vertex_0 || x.vertex_1 != y.vertex_1;
}

inline bool operator==(const HalfEdge& x, const HalfEdge& y) noexcept {
  return x.vertex_0 == y.vertex_0 && x.vertex_1 == y.vertex_1;
}

}  // namespace tvb::geodesic_internal
