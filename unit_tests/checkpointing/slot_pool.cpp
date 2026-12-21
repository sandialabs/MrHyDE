#include "trajectoryStore.hpp"

#include "Tpetra_Core.hpp"

#include <iostream>
#include <string>
#include <vector>

using namespace MrHyDE;

typedef TrajectoryStore<SolverNode> Store;
typedef Tpetra::Map<LO,GO,SolverNode> Map;
typedef Tpetra::MultiVector<ScalarT,LO,GO,SolverNode> MV;
typedef std::vector<Teuchos::RCP<MV> > Watch;

// Weak references to the pooled vectors on map (any map when null): they keep each identity without holding it.
static Watch watch(const Store::SlotPool & pool, const Teuchos::RCP<const Map> & map) {
  Watch w;
  for (const Store::State & u : pool) {
    if (map.is_null() || u[0]->getMap().get() == map.get()) {
      w.push_back(u[0].create_weak());
    }
  }
  return w;
}

static size_t alive(const Watch & w) {
  size_t n = 0;
  for (const Teuchos::RCP<MV> & v : w) {
    n += v.is_valid_ptr() ? 1 : 0;
  }
  return n;
}

// true when every pooled vector on map is one of w
static bool among(const Store::SlotPool & pool, const Teuchos::RCP<const Map> & map, const Watch & w) {
  for (const Store::State & u : pool) {
    bool found = !map.is_null() && u[0]->getMap().get() != map.get();
    for (size_t i = 0; !found && i < w.size(); ++i) {
      found = u[0].shares_resource(w[i]);
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

static void record(Store & store, const Store::State & u, const int N) {
  store.begin(N, u);
  for (int k = 0; k <= N; ++k) {
    store.record(k, u, 0.1*k, 0.1);
  }
}

static int check(const bool ok, const int rank, const std::string & what) {
  if (rank == 0) {
    std::cout << (ok ? "PASS" : "FAIL") << ": " << what << std::endl;
  }
  return ok ? 0 : 1;
}

int main(int argc, char ** argv) {
  Tpetra::ScopeGuard scope(&argc, &argv);
  int failures = 0;
  {
    Teuchos::RCP<MpiComm> comm = Teuchos::rcp(new MpiComm(MPI_COMM_WORLD));
    const int rank = comm->getRank(), np = comm->getSize();
    TrajectorySettings settings;
    settings.type = CheckpointType::Revolve;
    settings.num_checkpoints = 3;

    // The state store releases its slots; the tangent store then begins on the same maps and makes no new slot.
    std::vector<Teuchos::RCP<const Map> > maps(1, Teuchos::rcp(new Map(40, 0, comm)));
    std::vector<Teuchos::RCP<Tpetra::Import<LO,GO,SolverNode> > > none(1);
    Teuchos::RCP<Store::SlotPool> pool = Teuchos::rcp(new Store::SlotPool());
    Store state("state", true, settings, comm, maps, maps, none, true, pool);
    Store tangent("tangent", true, settings, comm, maps, maps, none, true, pool);
    Store::State u(1, Teuchos::rcp(new MV(maps[0], 1)));
    record(state, u, 10);
    state.release();
    const Watch released = watch(*pool, Teuchos::null);
    record(tangent, u, 10);
    const bool taken = pool->empty() && alive(released) == released.size();
    tangent.release();
    failures += check(!released.empty() && taken && pool->size() == released.size()
                      && among(*pool, Teuchos::null, released), rank, "the tangent store took the "
                      + std::to_string(released.size()) + " slots the state store released and made no new one");

    // A shorter sweep needs fewer checkpoints and puts the slots it drops back in the pool.
    record(state, u, 10);
    record(state, u, 3);
    failures += check(!pool->empty() && among(*pool, Teuchos::null, released) && alive(released) == released.size(),
                      rank, "a shorter sweep put the slots it dropped back in the pool ("
                      + std::to_string(pool->size()) + " of " + std::to_string(released.size()) + ")");

    // A ghost row that differs from its owner keeps the state on overlapped slots, while the zero tangent takes owned
    // ones; the tangent store keeps only two released slots, for its overlapped work vectors.
    const GO n = 20;
    std::vector<GO> own_rows, over_rows;
    for (GO i = 0; i < n; ++i) {
      own_rows.push_back(rank*n + i);
    }
    over_rows = own_rows;
    if (np > 1) {
      over_rows.push_back(((rank + 1) % np)*n);
    }
    const Tpetra::global_size_t any = Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();
    std::vector<Teuchos::RCP<const Map> > owned(1,
      Teuchos::rcp(new Map(any, Teuchos::ArrayView<const GO>(own_rows), 0, comm)));
    std::vector<Teuchos::RCP<const Map> > overlapped(1,
      Teuchos::rcp(new Map(any, Teuchos::ArrayView<const GO>(over_rows), 0, comm)));
    std::vector<Teuchos::RCP<Tpetra::Import<LO,GO,SolverNode> > > importers(1,
      Teuchos::rcp(new Tpetra::Import<LO,GO,SolverNode>(owned[0], overlapped[0])));
    Teuchos::RCP<Store::SlotPool> mixed = Teuchos::rcp(new Store::SlotPool());
    Store state2("state", true, settings, comm, owned, overlapped, importers, true, mixed);
    Store tangent2("tangent", true, settings, comm, owned, overlapped, importers, true, mixed);
    Store::State x(1, Teuchos::rcp(new MV(overlapped[0], 1))), w(1, Teuchos::rcp(new MV(overlapped[0], 1)));
    x[0]->putScalar(1.0);
    if (np > 1) {
      auto view = x[0]->getLocalViewHost(Tpetra::Access::ReadWrite);
      view(n, 0) = 2.0;
    }
    record(state2, x, 10);
    state2.release();
    const Watch over = watch(*mixed, overlapped[0]);
    const bool all_over = !over.empty() && over.size() == mixed->size();
    record(tangent2, w, 10);
    const bool none_idle = mixed->empty();
    const size_t kept = alive(over);
    tangent2.release();
    failures += check(all_over && none_idle && kept == 2 && watch(*mixed, overlapped[0]).size() == 2
                      && among(*mixed, overlapped[0], over), rank, "a store on owned slots took "
                      + std::to_string(kept) + " of the " + std::to_string(over.size())
                      + " overlapped slots in the pool, as work vectors, and freed the rest");

    // u_0 = 0 takes owned slots, so a later state whose ghost row differs from its owner must be refused when stored.
    Store state3("state", true, settings, comm, owned, overlapped, importers, true, Teuchos::null);
    Store::State y(1, Teuchos::rcp(new MV(overlapped[0], 1)));
    std::string refused;
    try {
      state3.begin(10, y);
      for (int k = 0; k <= 10; ++k) {
        y[0]->putScalar(1.0*k);
        if (np > 1 && k > 0) {
          auto view = y[0]->getLocalViewHost(Tpetra::Access::ReadWrite);
          view(n, 0) = 0.5;
        }
        state3.record(k, y, 0.1*k, 0.1);
      }
    }
    catch (const std::runtime_error & e) {
      refused = e.what();
    }
    failures += check(np < 2 || refused.find("has ghost rows that differ from their owners") != std::string::npos,
                      rank, "a later state whose ghost row differs from its owner is refused on owned slots");
  }
  return failures == 0 ? 0 : 1;
}
