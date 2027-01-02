package scallama.typed

import java.nio.file.{FileSystems, Files, Path}
import scala.collection.mutable
import scala.jdk.CollectionConverters.*
import scala.quoted.*
import scala.tasty.inspector.{Inspector, Tasty, TastyInspector}
import scala.util.Using

/** One place where a rule does not hold. */
private[typed] final case class Hit(rule: Rule, file: String, line: Int):
  def shown: String = s"$file:$line"

/** What the typed code of the engine is held to. Each rule stands for faults that came back several
  * times; `docs/rules.md` says which.
  */
private[typed] enum Rule(val why: String):
  case UncheckedSize extends Rule("the size of an allocation is a product of Ints that can overflow: Sizes.elements(a, b)")
  case NamedSize extends Rule("the size of an allocation has a name whose value is a product of Ints that can overflow: Sizes.elements(a, b)")
  case CheckedProduct extends Rule("what is required of a product of Ints can hold after it has overflowed: a factor as Long")
  case FieldSize extends Rule("a field of a model is a product of Ints that can overflow before anyone uses it: Math.multiplyExact(a, b)")
  case LateWidening extends Rule("a product of Ints is widened after it has overflowed: widen a factor first")
  case FileProduct extends Rule("a product of two numbers of a model file can overflow, and the file is then read wrongly: Sizes.elements(a, b), or a factor as Long")
  case BackendFault extends Rule("a fault of one backend is named outside of it: match MemoryFault, which every backend raises")
  case FaultUnread extends Rule("a card fault is caught without asking which: a terminal one must not be passed over")
  case FaultDropped extends Rule("a call to the card is wrapped in Try and its failure thrown away, a lost card's too: CudaError.optional")
  case RepeatedAggregate extends Rule("a value of a whole collection is worked out again for each of its elements: name it before")
  case AutoForgotten extends Rule("whether the device is Cuda leaves out Auto, which takes the card too: ask whether it is Cpu")
  case OpenModelMatch extends Rule("a new kind of model would take the last branch unseen: name every case")

/** Reads the typed trees (TASTy) that the compiler left beside the classes. */
private[typed] object TypedRules:
  /** Enums whose every case has to be thought of wherever they are told apart. (Architecture and GgmlType
    * have dozens of cases, of which a match rightly names a few.)
    */
  private val Kinds = Set("StrictToolFormat", "KvCacheType")

  /** The hits in the classes at `place`, a directory or a jar, whose path starts with one of `within`. */
  def of(place: Path, classpath: Seq[String], within: Seq[String] = Seq("")): Seq[Hit] =
    if Files.isDirectory(place) then read(place, classpath, within)
    else Using.resource(FileSystems.newFileSystem(place)) { jar =>
      val copy = Files.createTempDirectory("tasty")
      try
        for from <- below(jar.getPath("/")) if within.exists(from.toString.drop(1).startsWith) do
          val to = copy.resolve(from.toString.drop(1))
          Files.createDirectories(to.getParent)
          Files.copy(from, to): Unit
        read(copy, classpath, within)
      finally Using.resource(Files.walk(copy))(_.sorted(java.util.Comparator.reverseOrder[Path]).forEach(Files.delete(_)))
    }

  /** What throws away why a Try failed, and the classes whose methods call the driver. */
  private val Dropping = Set("toOption", "isSuccess", "isFailure", "getOrElse", "orElse", "foreach")
  private val Callers  = Set("scallama.cuda.Driver", "scallama.cuda.DeviceBlocks", "scallama.cuda.DriverContext", "scallama.cuda.DeviceMemory")

  /** What reads a whole collection for one value, and what runs a function for each element. */
  private val Aggregates = Set("max", "min", "sum", "product", "maxBy", "minBy", "maxOption", "minOption", "sorted", "reverse", "toSet", "distinct")
  private val Passes     = Set("map", "foreach", "filter", "filterNot", "flatMap", "exists", "forall", "count", "find", "indexWhere", "zipWithIndex", "collect", "withFilter", "partition")

  private def below(root: Path): List[Path] =
    Using.resource(Files.walk(root))(_.iterator.asScala.filter(_.toString.endsWith(".tasty")).toList)

  private def read(root: Path, classpath: Seq[String], within: Seq[String]): Seq[Hit] =
    val files = below(root).filter(file => within.exists(root.relativize(file).toString.startsWith)).map(_.toString).sorted
    val reader = Reader()
    TastyInspector.inspectAllTastyFiles(files, Nil, classpath.toList)(reader): Unit
    reader.hits.toSeq

  private final class Reader extends Inspector:
    val hits: mutable.LinkedHashSet[Hit] = mutable.LinkedHashSet()

    def inspect(using q: Quotes)(trees: List[Tasty[q.type]]): Unit =
      import q.reflect.*
      val int = TypeRepr.of[Int]
      def ofInt(t: Term) = t.tpe.widen =:= int
      def constant(t: Term) = t.tpe.widenTermRefByName match
        case ConstantType(_) => true
        case _               => false

      /** A product that is not known when it is compiled, alone or as a part of a sum. */
      def product(t: Term): Boolean = t match
        case Apply(Select(a, "*" | "<<"), List(b)) if ofInt(t) => !(constant(a) && constant(b))
        case Apply(Select(a, "+" | "-" | "/"), List(b)) if ofInt(t) => product(a) || product(b)
        case Inlined(None, _, inner) => product(inner)
        case Typed(inner, _) => product(inner)
        case NamedArg(_, inner) => product(inner)
        case _ => false

      /** A product of two numbers of which neither is known when it is compiled. */
      def ofTwo(t: Term): Boolean = t match
        case Apply(Select(a, "*"), List(b)) if ofInt(t) => !constant(a) && !constant(b) || ofTwo(a) || ofTwo(b)
        case Apply(Select(a, "+" | "-" | "/"), List(b)) if ofInt(t) => ofTwo(a) || ofTwo(b)
        case _ => false

      def caught(pattern: Tree): Option[Symbol] = pattern match
        case Typed(_, tpt)       => Some(tpt.tpe.typeSymbol)
        case TypedOrTest(_, tpt) => Some(tpt.tpe.typeSymbol)
        case Bind(_, inner)      => caught(inner)
        case _                   => None

      def open(pattern: Tree): Boolean = pattern match
        case Wildcard()     => true
        case Bind(_, inner) => open(inner)
        case _              => false

      /** A last branch that refuses is right: a new case is then turned away by name. */
      def refuses(body: Term): Boolean = body.tpe <:< TypeRepr.of[Left[Any, Any]] || body.tpe <:< TypeRepr.of[Nothing] || (body match
        case Block(_, last)           => refuses(last)
        case Inlined(_, _, last)      => refuses(last)
        case Typed(last, _)           => refuses(last)
        case Apply(TypeApply(Select(left, "apply"), _), _) => left.symbol.fullName == "scala.util.Left"
        case _                        => false)

      def calls(body: Tree): Boolean =
        val found = new TreeAccumulator[Boolean]:
          def foldTree(seen: Boolean, tree: Tree)(owner: Symbol): Boolean = seen || (tree match
            case at: Ref if at.symbol.isDefDef && Callers(at.symbol.owner.fullName) => true
            case _ => foldOverTree(seen, tree)(owner))
        found.foldTree(false, body)(Symbol.spliceOwner)

      /** The value whose elements a pass goes through, also where an array or a string is wrapped for it. */
      def named(t: Term): Option[Symbol] = t match
        case at: Ref if at.symbol.isValDef && !at.symbol.flags.is(Flags.Module) => Some(at.symbol)
        case Select(inner, "indices" | "zipWithIndex" | "iterator" | "view") => named(inner)
        case Apply(wrap, List(inner)) if wrap.symbol.name.endsWith("Ops") || wrap.symbol.name.startsWith("wrap") => named(inner)
        case TypeApply(inner, _)                            => named(inner)
        case _                                              => None

      object Extension:
        def unapply(function: Term): Option[String] = function match
          case TypeApply(inner, _)                                            => unapply(inner)
          case Select(at, name) if at.symbol.fullName.startsWith("scala.IArray") => Some(name)
          case _                                                              => None

      object PassOver:
        def unapply(function: Term): Option[Symbol] = function match
          case TypeApply(inner, _)                 => unapply(inner)
          case Select(inner, name) if Passes(name) => named(inner)
          // `IArray` has its methods as extensions: map(xs)(f).
          case Apply(Extension(name), List(inner)) if Passes(name) => named(inner)
          case _                                   => None

      def aggregates(over: Symbol, body: Tree): Option[Tree] =
        val found = new TreeAccumulator[Option[Tree]]:
          def foldTree(seen: Option[Tree], tree: Tree)(owner: Symbol): Option[Tree] = seen.orElse(tree match
            case Select(inner, name) if Aggregates(name) && named(inner).contains(over) => Some(tree)
            case Apply(Extension(name), List(inner)) if Aggregates(name) && named(inner).contains(over) => Some(tree)
            case _ => foldOverTree(None, tree)(owner))
        found.foldTree(None, body)(Symbol.spliceOwner)

      /** Values that are named for a product of Ints. */
      val products = mutable.Set.empty[Symbol]
      val naming = new TreeTraverser:
        override def traverseTree(tree: Tree)(owner: Symbol): Unit =
          tree match
            case named @ ValDef(_, _, Some(value)) if product(value) => products += named.symbol
            case _ => ()
          super.traverseTree(tree)(owner)
      def byName(t: Term): Boolean =
        val found = new TreeAccumulator[Boolean]:
          def foldTree(seen: Boolean, tree: Tree)(owner: Symbol): Boolean = seen || (tree match
            case at: Ref if products(at.symbol) => true
            case _ => foldOverTree(seen, tree)(owner))
        found.foldTree(false, t)(Symbol.spliceOwner)
      def compares(t: Term): Boolean = t match
        case Apply(Select(a, "==" | "<=" | ">=" | "<" | ">" | "!="), List(b)) => product(a) || product(b)
        case Apply(Select(a, "&&" | "||"), List(b)) => compares(a) || compares(b)
        case Inlined(None, _, inner) => compares(inner)
        case _ => false

      final class Rules(file: String) extends TreeTraverser:
        private val inCuda = file.contains("/cuda/")
        // Dequant only fills arrays that are there.
        private val ofModels = Seq("/model/", "/vision/", "/audio/").exists(file.contains) || file.startsWith("scallama/typed/")
        private val readsFiles = file.contains("/gguf/") && !file.endsWith("/Dequant.scala") || file.endsWith("Config.scala")
        private def hit(rule: Rule, at: Tree): Unit = hits += Hit(rule, file, at.pos.startLine + 1)

        private def faults(cases: List[CaseDef]): Unit = cases.foreach { c =>
          if caught(c.pattern).exists(_.fullName == "scallama.cuda.CudaError") then
            if !inCuda then hit(Rule.BackendFault, c)
            else if c.guard.isEmpty && open(c.pattern match { case Typed(inner, _) => inner; case TypedOrTest(inner, _) => inner; case other => other }) then hit(Rule.FaultUnread, c)
        }

        override def traverseTree(tree: Tree)(owner: Symbol): Unit =
          tree match
            case Apply(function, args) if args.exists { case t: Term => product(t); case null => false } && allocates(function.symbol) => hit(Rule.UncheckedSize, tree)
            case Apply(function, args) if args.exists { case t: Term => byName(t); case null => false } && ofModels && (allocates(function.symbol) || multiplies(function.symbol)) => hit(Rule.NamedSize, tree)
            case Apply(function, List(asked, _*)) if ofModels && function.symbol.fullName == "scala.Predef$.require" && compares(asked) => hit(Rule.CheckedProduct, tree)
            case Select(Apply(TypeApply(Select(made, "apply"), _), List(body)), name) if Dropping(name) && made.symbol.fullName == "scala.util.Try" && calls(body) =>
              hit(Rule.FaultDropped, tree)
            case field @ ValDef(_, _, Some(value)) if ofModels && field.symbol.owner.isClassDef && ofTwo(value) => hit(Rule.FieldSize, tree)
            case made @ Apply(Select(a, "*"), List(b)) if readsFiles && ofInt(made) && !constant(a) && !constant(b) => hit(Rule.FileProduct, tree)
            case Apply(PassOver(over), args) if args.exists(aggregates(over, _).isDefined) => hit(Rule.RepeatedAggregate, tree)
            case Apply(Select(asked, "==" | "!="), List(other)) if Seq(asked, other).exists(_.symbol.fullName == "scallama.Device$.Cuda") => hit(Rule.AutoForgotten, tree)
            case Select(inner, "toLong") if product(inner) => hit(Rule.LateWidening, tree)
            case Match(scrutinee, cases) =>
              val kind = scrutinee.tpe.widen.dealias.typeSymbol
              if kind.fullName.startsWith("scallama") && Kinds(kind.name) && cases.lastOption.exists(c => c.guard.isEmpty && open(c.pattern) && !refuses(c.rhs)) then hit(Rule.OpenModelMatch, cases.last)
              faults(cases)
            case Try(_, cases, _) => faults(cases)
            case _ => ()
          super.traverseTree(tree)(owner)

        /** What refuses a product that an Int cannot hold, which comes too late for a factor that is one itself. */
        private def multiplies(s: Symbol): Boolean = s.name == "multiplyExact" || s.owner.fullName == "scallama.Sizes$"

        private def allocates(s: Symbol): Boolean =
          s.isClassConstructor && s.owner.fullName == "scala.Array" ||
            (s.name == "ofDim" || s.name == "fill") && s.owner.fullName == "scala.Array$" ||
            (s.name.startsWith("alloc") || s.name == "scratch") && s.owner.fullName.startsWith("scallama")

      for tree <- trees do naming.traverseTree(tree.ast)(Symbol.spliceOwner)
      for tree <- trees do
        val path = tree.ast.pos.sourceFile.path
        Rules(path.drop(path.lastIndexOf("/scallama/") + 1)).traverseTree(tree.ast)(Symbol.spliceOwner)
