package scallama.cuda.properties

import scallama.properties.PropertySuite

/** The slab pool of the arena over a fake driver, with shortage and failing states (no card). */
class PagePoolPropertySuite extends PropertySuite:
  checkAll("every property of the slab pool, in one pass over the cases", PagePoolTarget, 300, 8, 60)

  checkAll(PageReserveTarget.properties.head, PageReserveTarget, 300, 2, 8)
